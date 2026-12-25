"""Real training windows (scripts/prep_real_clips.py shards) mixed into the simulator's batches (Stage A,
docs/REAL_DATA_TRAINING.md)."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import torch


class RealPool:
    """All shards of a prep_real_clips.py directory in memory: feats float16 [N, 801, 3], key float16 [N, 401],
    has_key [N], targets (concatenated int8 + offsets)."""

    def __init__(self, directory: str | Path, seed: int = 0):
        files = sorted(glob.glob(str(Path(directory) / "*.npz")))
        if not files:
            raise FileNotFoundError(f"no .npz shards in {directory}")
        feats, keys, has, tg, lens = [], [], [], [], []
        for f in files:
            z = np.load(f)
            feats.append(z["feats"])
            keys.append(z["key"])
            has.append(z["has_key"])
            o = z["offsets"]
            tg.append(z["targets"].astype(np.int64))
            lens.append(np.diff(o))
        self.feats = np.concatenate(feats)
        self.key = np.concatenate(keys)
        self.has_key = np.concatenate(has)
        self.targets = np.concatenate(tg)
        self.lens = np.concatenate(lens)
        self.offsets = np.concatenate([[0], np.cumsum(self.lens)])
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.feats)

    def sample(self, n: int):
        idx = self.rng.integers(len(self), size=n)
        f = torch.from_numpy(self.feats[idx].astype(np.float32))[:, None]          # [n, 1, 801, 3]
        t = [torch.from_numpy(self.targets[self.offsets[i]:self.offsets[i + 1]]) for i in idx]
        return f, t, torch.from_numpy(self.key[idx].astype(np.float32)), torch.from_numpy(self.has_key[idx])


def mix_batch(batch, pool: RealPool, n_real: int, real_key: bool):
    """Replace the last n_real rows of a simulator batch (feats, targets, tlen, snr, key, snr_frames) with real
    windows. Returns the batch plus a key-loss mask [B, T'] (0 for real rows without marks or without real_key)."""
    feats, targets, tlen, snr = batch[:4]
    B = feats.shape[0]
    key_mask = torch.ones(B, batch[4].shape[1]) if len(batch) > 4 else None
    if n_real <= 0:
        return tuple(batch) + (key_mask,)
    keep = B - n_real
    f, t, k, hk = pool.sample(n_real)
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
        key_mask[keep:] = (hk.float()[:, None] if real_key else 0.0)
        out += [key_t, snr_t]
    return tuple(out) + (key_mask,)
