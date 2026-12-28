"""Windowed decoding of a long over with a narrow model, as SDRIAK's deepcw2n backend reads a channel
(hints/sdriak/DeepCW.md, "The v2 narrow decoder, end to end"):

- the STFT keeps 11 bins of 12.5 Hz around the channel centre (737.5-862.5 Hz here);
- per window, the bins' magnitudes summed over time give the profile; the line bin p is its maximum,
  clamped to 1..9; the tile is bins p-1..p+1 (so a tone off the centre is re-centred, as in the skimmer);
- each tile is normalised by itself (noise_q90_log1p), or, for a model trained on the running
  normalisation (ModelConfig.input_norm "running", track B), cut from the over normalised as a stream
  (causal 3 s level + the gain channel; the over's 3-bin slice p normalised once and cached);
- windows are joined by e04's posterior stitcher (subnoise/eval/stitch.py, StitchCfg: windows every
  step from left context before the frozen point, log-probs averaged with ramps, the default setting
  SDRIAK's baseline uses), or, with a Stitch config, spliced: window k commits its output frames
  [L, L + S) with no averaging (too little left context for slow keying at L = 1 s).

Not modelled: the gate (no output on an empty channel), the 16 ms hop of the channelizer path (here the
model's own 15 ms).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import FeatureConfig
from ..decode import greedy_decode
from ..features import complex_features, normalize, running_normalize, stft_complex
from .stitch import PosteriorStitcher, StitchCfg, StreamState

FPS_OUT = 3200 / 96   # output frames a second
WIDE = FeatureConfig(min_freq_hz=737.5, max_freq_hz=862.5)   # 11 bins, centre bin 5 = 800 Hz
assert WIDE.n_bins == 11


def over_mag(x3200: np.ndarray, short_win: int = 0) -> np.ndarray:
    """Audio at the tile rate (3200 Hz, line near 800 Hz) -> the magnitudes a Decoder takes: [T, 11], or with
    short_win (a multi-resolution model) [T, 22] = the 80 ms bins, then the same bins from the short window."""
    m = np.abs(stft_complex(x3200, WIDE)).astype(np.float32)
    if short_win <= 0:
        return m
    from dataclasses import replace
    s = np.abs(stft_complex(x3200, replace(WIDE, win_length=short_win))).astype(np.float32)
    return np.concatenate([m, s], 1)


def model_short_win(model) -> int:
    return int(getattr(getattr(model, "cfg", None), "short_win", 0) or 0)


@dataclass
class Stitch:
    """The plain splice (no averaging): window k commits its frames [L, L + S)."""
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


class TileMaker:
    """Tiles of one over: bins p-1..p+1 of frames [a, b), the line bin p picked per window (or fixed_p: a
    channel centred on the target, as a skimmer gives each signal its own). A complex over [T, 11] with a
    coherent model (repr "logpolar" / "linear"): [3, W, 3] tiles with the phase channels."""

    def __init__(self, mag11: np.ndarray, norm: str = "window", repr_: str = "mag", fixed_p: int | None = None):
        self.z = mag11 if np.iscomplexobj(mag11) else None
        self.mag = np.abs(mag11).astype(np.float32) if self.z is not None else mag11
        self.short = None
        if self.mag.shape[1] == 22:             # over_mag(short_win): 80 ms bins, then the short window's
            self.mag, self.short = self.mag[:, :11], self.mag[:, 11:]
        self.norm, self.repr, self.fixed_p, self.cache = norm, repr_, fixed_p, {}
        if repr_ != "mag" and (self.z is None or norm != "window"):
            raise ValueError("coherent input needs complex overs and the window normalisation")

    def __call__(self, a: int, b: int) -> np.ndarray:
        w = self.mag[a:b]
        p = self.fixed_p if self.fixed_p is not None else int(np.clip(np.argmax(w.sum(0)), 1, 9))
        if self.repr != "mag":
            return complex_features(self.z[a:b, p - 1:p + 2], self.repr)   # [3, W, 3]
        if self.norm == "window":
            return normalize(w[:, p - 1:p + 2])                # [W, 3]
        return self.running(p)[:, a:b]                         # [2, W, 3]

    def running(self, p: int) -> np.ndarray:
        """The whole over's slice p normalised as a stream (cached) -> [2, T, 3]."""
        if p not in self.cache:
            def norm(m):
                sl = np.ascontiguousarray(m[:, p - 1:p + 2], np.float32)
                try:
                    from .. import _csim
                    return _csim.normalize_running(sl)
                except ImportError:
                    return running_normalize(sl, FeatureConfig(normalization="running"))
            r = norm(self.mag)
            if self.short is not None:          # [L, gain, L_short]
                r = np.concatenate([r, norm(self.short)[:1]], 0)
            self.cache[p] = r
        return self.cache[p]


def tiles_for_over(mag11: np.ndarray, st: Stitch, fps: float, norm: str = "window", repr_: str = "mag",
                   fixed_p: int | None = None):
    """mag11 [T, 11] -> (tiles [n_win, (2,) W, 3] normalised, plan)."""
    plan = plan_windows(mag11.shape[0], st, fps)
    tm = TileMaker(mag11, norm, repr_, fixed_p)
    return [tm(a, b) for a, b, _, _ in plan], plan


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
                 stitch: StitchCfg | Stitch | None = None, feature: FeatureConfig | None = None,
                 stream: bool = False):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.batch = batch
        self.stitch = stitch if stitch is not None else StitchCfg()
        self.fps = (feature or FeatureConfig()).sample_rate / (feature or FeatureConfig()).hop_length
        self.norm = getattr(getattr(model, "cfg", None), "input_norm", "window")
        self.repr = getattr(getattr(model, "cfg", None), "input_repr", "mag")
        self.stream = stream
        if getattr(getattr(model, "cfg", None), "end_pad", 0) > 0:
            # an explicit end-of-stream cue: only a one-pass decode knows the real end (a stitcher's window
            # ends are crops), so such models always decode as a live stream would
            self.stream = stream = True
        if stream and not getattr(model, "stream_ready", False):
            raise ValueError("streaming decode needs a stream-ready model (NarrowConformer.stream_ready)")

    @torch.no_grad()
    def _run(self, tiles: list[np.ndarray], with_key: bool = False):
        """-> log-probs per tile, or with_key (aux_heads models): (log-probs, key-down probability) per tile."""
        out: list = [None] * len(tiles)
        by_len: dict[int, list[int]] = {}
        for i, t in enumerate(tiles):
            by_len.setdefault(t.shape[-2], []).append(i)       # frames ([W, 3] or [2, W, 3])
        for idx in by_len.values():
            for j in range(0, len(idx), self.batch):
                sel = idx[j:j + self.batch]
                x = np.stack([tiles[i] for i in sel])
                x = torch.from_numpy(x[:, None] if x.ndim == 3 else x).to(self.device)
                if with_key:
                    lp, kl, _ = self.model(x, return_aux=True)
                    lp, kp = lp.float().cpu().numpy(), torch.sigmoid(kl.float()).cpu().numpy()
                    for i, l, k in zip(sel, lp, kp):
                        out[i] = (l, k)
                else:
                    lp = self.model(x).float().cpu().numpy()
                    for i, l in zip(sel, lp):
                        out[i] = l
        return out  # type: ignore[return-value]

    @property
    def short_win(self) -> int:
        """A multi-resolution model's short window (samples at 3200 Hz): decode its overs from over_mag(x, short_win)."""
        return model_short_win(self.model)

    @property
    def wants_complex(self) -> bool:
        """The model reads the phase: pass complex overs [T, 11] (magnitude models take either)."""
        return self.repr != "mag"

    def decode_many(self, mags: list[np.ndarray], fixed_p: list[int | None] | None = None) -> list[str]:
        """[T, 11] magnitude (or complex) spectrograms of whole overs -> decoded texts. fixed_p: per over, the
        line bin to use instead of picking it per window."""
        fixed_p = fixed_p or [None] * len(mags)
        if self.stream:
            if self.wants_complex:
                raise ValueError("the one-pass decode reads magnitudes (running normalisation)")
            return self._decode_onepass(mags, fixed_p)
        if isinstance(self.stitch, StitchCfg):
            return self._decode_stream(mags, fixed_p)
        all_tiles, spans, plans = [], [], []
        for m, fp in zip(mags, fixed_p):
            t, plan = tiles_for_over(m, self.stitch, self.fps, self.norm, self.repr, fp)
            spans.append((len(all_tiles), len(all_tiles) + len(t)))
            all_tiles += t
            plans.append(plan)
        lps = self._run(all_tiles)
        return [greedy_decode(splice(lps[a:b], plan)) for (a, b), plan in zip(spans, plans)]

    @torch.no_grad()
    def _decode_onepass(self, mags: list[np.ndarray], fixed_p: list[int | None] | None = None) -> list[str]:
        """No windows: each over as one stream through a stream-ready model (subnoise.streaming), the CTC
        output read once by the stitcher's decoding (its word-gap rule) as a single final window."""
        from ..streaming import stream_features, stream_forward
        cfg = self.stitch if isinstance(self.stitch, StitchCfg) else StitchCfg()
        with_key = cfg.needs_key
        fixed_p = fixed_p or [None] * len(mags)
        feats = [stream_features(m, TileMaker(m, "running").running, self.fps, fixed_p=fp)
                 for m, fp in zip(mags, fixed_p)]
        out: list[str] = [""] * len(mags)
        by_len: dict[int, list[int]] = {}
        for i, f in enumerate(feats):
            by_len.setdefault(f.shape[1], []).append(i)
        n_per = max(1, self.batch // 8)
        for idx in by_len.values():
            for j in range(0, len(idx), n_per):
                sel = idx[j:j + n_per]
                x = torch.from_numpy(np.stack([feats[i] for i in sel])).to(self.device)
                r = stream_forward(self.model, x, return_aux=with_key)
                lp, kp = (r[0], torch.sigmoid(r[1].float())) if with_key else (r, None)
                lp = lp.float().cpu().numpy()
                for n, i in enumerate(sel):
                    st = PosteriorStitcher(cfg)
                    st.add_window(0, lp[n], True, kp[n].cpu().numpy() if kp is not None else None)
                    st.take(True)
                    out[i] = st.transcript
        return out

    @torch.no_grad()
    def decode_timed(self, mag: np.ndarray, fixed_p: int | None = None, step_s: float = 3.0):
        """One long over -> [(seconds, text appended)] as a live decoder would commit it: e04's stitcher step by
        step, or (stream) the one-pass output fed to the stitcher's decoding in step_s chunks."""
        cfg = self.stitch if isinstance(self.stitch, StitchCfg) else StitchCfg()
        with_key = cfg.needs_key
        out = []
        if self.stream:
            from ..streaming import stream_features, stream_forward
            f = stream_features(mag, TileMaker(mag, "running").running, self.fps, fixed_p=fixed_p)
            r = stream_forward(self.model, torch.from_numpy(f[None]).to(self.device), return_aux=with_key)
            lp = (r[0] if with_key else r)[0].float().cpu().numpy()
            kp = torch.sigmoid(r[1][0].float()).cpu().numpy() if with_key else None
            st = PosteriorStitcher(cfg)
            step = max(1, round(step_s * FPS_OUT))
            for a in range(0, len(lp), step):
                b = min(len(lp), a + step)
                st.add_window(a, lp[a:b], b >= len(lp), kp[a:b] if kp is not None else None)
                t = st.take(b >= len(lp))
                if t:
                    out.append((b / FPS_OUT, t))
            return out
        state = StreamState((mag.shape[0] - 1) * 48, cfg)
        maker = TileMaker(mag, self.norm, self.repr, fixed_p)
        while not state.done:
            start, end, final = state.next_window()
            a = 2 * start
            b = min(mag.shape[0], a + 1 + (end - start * 96) // 48)
            r = self._run([maker(a, b)], with_key)[0]
            before = len(state.st.transcript)
            if with_key:
                state.feed(start, r[0], final, r[1])
            else:
                state.feed(start, r, final)
            if len(state.st.transcript) > before:
                out.append((end / 3200, state.st.transcript[before:]))
        return out

    def _decode_stream(self, mags: list[np.ndarray], fixed_p: list[int | None] | None = None) -> list[str]:
        """All overs stepped together through e04's streaming loop, each step's windows run as batches."""
        states = [StreamState((m.shape[0] - 1) * 48, self.stitch) for m in mags]
        makers = [TileMaker(m, self.norm, self.repr, fp) for m, fp in zip(mags, fixed_p or [None] * len(mags))]
        while True:
            active = [i for i, s in enumerate(states) if not s.done]
            if not active:
                break
            jobs, tiles = [], []
            for i in active:
                start, end, final = states[i].next_window()
                a = 2 * start                                   # input frames: hop 48, stride 2
                b = min(mags[i].shape[0], a + 1 + (end - start * 96) // 48)
                tiles.append(makers[i](a, b))
                jobs.append((i, start, final))
            with_key = self.stitch.needs_key
            for (i, start, final), r in zip(jobs, self._run(tiles, with_key)):
                if with_key:
                    states[i].feed(start, r[0], final, r[1])
                else:
                    states[i].feed(start, r, final)
        return [s.st.transcript for s in states]
