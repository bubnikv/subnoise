"""Real training windows (scripts/prep_real_clips.py shards) mixed into the simulator's batches (Stage A,
docs/REAL_DATA_TRAINING.md)."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch


class RealPool:
    """All shards of a prep_real_clips.py directory in memory: feats float16 [N, 801, 3] (window normalisation)
    or [N, 2, 801, 3] (running: normalised bins, gain), key float16 [N, 401], has_key [N], targets (concatenated
    int8 + offsets). `norm` is the shards' recorded normalisation (shards without the field: "window");
    check(cfg) refuses a model whose input it does not match."""

    def __init__(self, directory: str | Path, seed: int = 0):
        files = sorted(glob.glob(str(Path(directory) / "*.npz")))
        if not files:
            raise FileNotFoundError(f"no .npz shards in {directory}")
        feats, keys, kms, has, tg, lens, norms = [], [], [], [], [], [], set()
        for f in files:
            z = np.load(f)
            norms.add(str(z["norm"]) if "norm" in z.files else "window")
            feats.append(z["feats"])
            keys.append(z["key"])
            kms.append(z["key_mask"] if "key_mask" in z.files else np.ones_like(z["key"]))   # per-frame mask
            has.append(z["has_key"])
            o = z["offsets"]
            tg.append(z["targets"].astype(np.int64))
            lens.append(np.diff(o))
        if len(norms) != 1:
            raise ValueError(f"{directory}: shards of different normalisations {sorted(norms)}")
        self.norm = norms.pop()
        self.feats = np.concatenate(feats)
        self.channels = 1 if self.feats.ndim == 3 else self.feats.shape[1]
        if (self.norm == "window") != (self.channels == 1):
            raise ValueError(f"{directory}: {self.norm} shards with {self.channels} channels")
        self.key = np.concatenate(keys)
        self.key_mask = np.concatenate(kms)
        self.has_key = np.concatenate(has)
        self.targets = np.concatenate(tg)
        self.lens = np.concatenate(lens)
        self.offsets = np.concatenate([[0], np.cumsum(self.lens)])
        self.rng = np.random.default_rng(seed)

    def check(self, cfg) -> None:
        """The model's input contract against the shards: normalisation, channels, magnitude input."""
        want = (cfg.input_norm, cfg.in_channels, getattr(cfg, "input_repr", "mag"))
        have = (self.norm, self.channels, "mag")
        if want != have:
            raise ValueError(f"real shards are (norm, channels, repr) = {have}, the model takes {want}: prepare "
                             f"matching shards (scripts/prep_real_clips.py --input-norm {cfg.input_norm})")

    def __len__(self) -> int:
        return len(self.feats)

    def sample(self, n: int):
        idx = self.rng.integers(len(self), size=n)
        f = torch.from_numpy(self.feats[idx].astype(np.float32))
        if f.ndim == 3:
            f = f[:, None]                                                      # [n, C, 801, 3]
        t = [torch.from_numpy(self.targets[self.offsets[i]:self.offsets[i + 1]]) for i in idx]
        return (f, t, torch.from_numpy(self.key[idx].astype(np.float32)), torch.from_numpy(self.has_key[idx]),
                torch.from_numpy(self.key_mask[idx].astype(np.float32)))


def mix_batch(batch, pool: RealPool, n_real: int, real_key: bool):
    """Replace the last n_real rows of a simulator batch (feats, targets, tlen, snr, key, snr_frames) with real
    windows. Returns the batch plus a key-loss mask [B, T'] (0 for real rows without marks or without real_key)."""
    feats, targets, tlen, snr = batch[:4]
    B = feats.shape[0]
    key_mask = torch.ones(B, batch[4].shape[1]) if len(batch) > 4 else None
    if n_real <= 0:
        return tuple(batch) + (key_mask,)
    keep = B - n_real
    f, t, k, hk, km = pool.sample(n_real)
    if f.shape[1:] != feats.shape[1:]:          # no silent broadcast of one channel into several
        raise ValueError(f"real windows {tuple(f.shape[1:])} do not match the batch's {tuple(feats.shape[1:])}")
    feats = feats.clone()
    feats[keep:] = f
    parts = list(torch.split(targets, tlen.tolist()))[:keep] + t
    targets = torch.cat(parts)
    tlen = torch.tensor([len(p) for p in parts], dtype=torch.long)
    snr = snr.clone()
    snr[keep:] = float("nan")
    out = [feats, targets, tlen, snr]
    if len(batch) > 4:
        key_t, snr_t = batch[4].clone(), batch[5].clone()
        key_t[keep:] = k
        snr_t[keep:] = float("nan")
        key_mask[keep:] = (hk.float()[:, None] * km if real_key else 0.0)   # frames at mark edges masked
        out += [key_t, snr_t]
    return tuple(out) + (key_mask,)
