"""On-the-fly synthetic training data (infinite IterableDataset) for CTC training."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .config import CHAR_TO_INDEX, FeatureConfig
from .features import audio_to_features
from .sim.scene import SNR500_RANGE, random_scene_config, render_scene


def encode_text(text: str) -> list[int]:
    return [CHAR_TO_INDEX[c] for c in " ".join(text.split()) if c in CHAR_TO_INDEX]


class SyntheticCW(IterableDataset):
    def __init__(self, seed: int = 0, duration_s: float = 12.0, n_ant: int = 1, difficulty: float = 1.0,
                 snr_range=SNR500_RANGE, feature: FeatureConfig | None = None, p_agc: float = 0.0,
                 p_pauses: float = 0.0, p_short: float = 0.0, p_phase: float = 0.0,
                 p_edge: float = 0.0, p_farnsworth: float = 0.0):
        self.seed, self.duration_s, self.n_ant = seed, duration_s, n_ant
        self.snr_range = snr_range
        self.p_agc = p_agc
        self.p_pauses = p_pauses
        self.p_short = p_short
        self.p_phase = p_phase
        self.p_edge = p_edge
        self.p_farnsworth = p_farnsworth
        self.feature = feature or FeatureConfig()
        # Shared across DataLoader worker processes so the trainer can ramp a curriculum.
        import multiprocessing as mp
        self._difficulty = mp.Value("d", difficulty, lock=False)

    @property
    def difficulty(self) -> float:
        return float(self._difficulty.value)

    @difficulty.setter
    def difficulty(self, v: float) -> None:
        self._difficulty.value = float(v)

    def sample(self, rng: np.random.Generator):
        cfg = random_scene_config(rng, self.difficulty, self.duration_s, self.n_ant,
                                  self.feature.center_hz, self.snr_range, p_agc=self.p_agc, p_pauses=self.p_pauses,
                                  p_short=self.p_short, p_phase=self.p_phase,
                                  p_edge=self.p_edge, p_farnsworth=self.p_farnsworth)
        scene = render_scene(cfg, rng)
        feats = audio_to_features(scene.audio, self.feature)  # [n_ant, T, F]
        snr = cfg.target.snr_db if cfg.target is not None else float("nan")
        return feats, encode_text(scene.target_text), snr

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, torch.initial_seed() % (2**31)])
        while True:
            feats, target, snr = self.sample(rng)
            yield torch.from_numpy(feats), torch.tensor(target, dtype=torch.long), snr


def collate(batch):
    feats = torch.stack([b[0] for b in batch])  # fixed duration -> same T
    targets = [b[1] for b in batch]
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat = torch.cat(targets) if targets else torch.zeros(0, dtype=torch.long)
    snr = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    return feats, flat, target_lengths, snr


def make_fixed_set(n: int, seed: int, **kw) -> list:
    """Deterministic validation set of (feats, target, snr) tuples."""
    ds = SyntheticCW(seed=seed, **kw)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        f, t, s = ds.sample(rng)
        out.append((torch.from_numpy(f), torch.tensor(t, dtype=torch.long), s))
    return out
