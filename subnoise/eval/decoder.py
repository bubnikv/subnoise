"""Windowed decoding of a long over with a narrow model, as SDRIAK's deepcw2n backend reads a channel
(hints/sdriak/DeepCW.md, "The v2 narrow decoder, end to end"):

- the STFT keeps 11 bins of 12.5 Hz around the channel centre (737.5-862.5 Hz here);
- per window, the bins' magnitudes summed over time give the profile; the line bin p is its maximum,
  clamped to 1..9; the tile is bins p-1..p+1 (so a tone off the centre is re-centred, as in the skimmer);
- each tile is normalised by itself (noise_q90_log1p);
- windows are L s of left context + G s of freeze guard + S s of step; window k commits its output
  frames [L, L + S) (the first from 0, the last to the end), spliced into one stream, then greedy CTC.

Not modelled: the gate (no output on an empty channel), the stitcher's posterior averaging over the
seams, the 16 ms hop of the channelizer path (here the model's own 15 ms).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import FeatureConfig
from ..decode import greedy_decode
from ..features import normalize

WIDE = FeatureConfig(min_freq_hz=737.5, max_freq_hz=862.5)   # 11 bins, centre bin 5 = 800 Hz
assert WIDE.n_bins == 11


@dataclass
class Stitch:
    left_s: float = 1.0
    guard_s: float = 2.0
    step_s: float = 3.0


def _even(x: float) -> int:
    return int(round(x / 2.0)) * 2


def plan_windows(n_frames: int, st: Stitch, fps: float) -> list[tuple[int, int, int, int]]:
    """[(start, end, keep_from, keep_to)] in input frames; starts and keeps on even frames."""
    L, G, S = _even(st.left_s * fps), _even(st.guard_s * fps), max(_even(st.step_s * fps), 2)
    W = L + G + S
    if n_frames <= W:
        return [(0, n_frames, 0, n_frames)]
    out = []
    keep = 0
    start = 0
    while True:
        end = start + W
        if end >= n_frames:
            start = max(0, (n_frames - W) // 2 * 2)
            out.append((start, n_frames, keep, n_frames))
            break
        out.append((start, end, keep, start + L + S))
        keep = start + L + S
        start += S
    return out


def tiles_for_over(mag11: np.ndarray, st: Stitch, fps: float):
    """mag11 [T, 11] -> (tiles [n_win, W, 3] normalised, plan)."""
    plan = plan_windows(mag11.shape[0], st, fps)
    tiles = []
    for a, b, _, _ in plan:
        w = mag11[a:b]
        p = int(np.clip(np.argmax(w.sum(0)), 1, 9))
        tiles.append(normalize(w[:, p - 1:p + 2]))
    return tiles, plan


def splice(logps: list[np.ndarray], plan) -> np.ndarray:
    """Per-window log-probs [To, C] -> the committed stream [sum, C]."""
    parts = []
    for lp, (a, _, k0, k1) in zip(logps, plan):
        lo, hi = (k0 - a) // 2, (k1 - a + 1) // 2
        parts.append(lp[lo:hi])
    return np.concatenate(parts)


class Decoder:
    """Runs a narrow model on batches of tiles. model: [B, 1, T, 3] -> log-probs [B, T', 42]."""

    def __init__(self, model: torch.nn.Module, device: str | None = None, batch: int = 256,
                 stitch: Stitch | None = None, feature: FeatureConfig | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.batch = batch
        self.stitch = stitch or Stitch()
        self.fps = (feature or FeatureConfig()).sample_rate / (feature or FeatureConfig()).hop_length

    @torch.no_grad()
    def _run(self, tiles: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray | None] = [None] * len(tiles)
        by_len: dict[int, list[int]] = {}
        for i, t in enumerate(tiles):
            by_len.setdefault(t.shape[0], []).append(i)
        for idx in by_len.values():
            for j in range(0, len(idx), self.batch):
                sel = idx[j:j + self.batch]
                x = torch.from_numpy(np.stack([tiles[i] for i in sel])[:, None]).to(self.device)
                lp = self.model(x).float().cpu().numpy()
                for i, l in zip(sel, lp):
                    out[i] = l
        return out  # type: ignore[return-value]

    def decode_many(self, mags: list[np.ndarray]) -> list[str]:
        """[T, 11] magnitude spectrograms of whole overs -> decoded texts."""
        all_tiles, spans, plans = [], [], []
        for m in mags:
            t, plan = tiles_for_over(m, self.stitch, self.fps)
            spans.append((len(all_tiles), len(all_tiles) + len(t)))
            all_tiles += t
            plans.append(plan)
        lps = self._run(all_tiles)
        return [greedy_decode(splice(lps[a:b], plan)) for (a, b), plan in zip(spans, plans)]
