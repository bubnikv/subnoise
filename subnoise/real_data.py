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

    def __init__(self, directory: str | Path, seed: int = 0, as_kind: int | None = None,
                 posteriors: str | None = None, balance: float = 0.0):
        """as_kind: every window gets this label kind (2: unlabeled, distillation only), whatever its shard says.
        posteriors: a tag of scripts/kd_posteriors.py; only shards with <directory>/post-<tag>/<shard> are loaded,
        and post_idx / post_lp [N, 401, k] hold the teacher's top-k classes and log-probabilities.
        balance: windows drawn with weight n_rec ** -balance, n_rec the number of windows of their recording
        (<directory>/clip_recording.tsv, scripts/real_recordings.py): 0 uniform (the default, as before), 0.5 square
        root, 1 every recording equally often."""
        files = sorted(glob.glob(str(Path(directory) / "*.npz")))
        self.post_idx = self.post_lp = None
        self.skipped = 0
        if posteriors is not None:
            pdir = Path(directory) / f"post-{posteriors}"
            have = [f for f in files if (pdir / Path(f).name).exists()]
            self.skipped = len(files) - len(have)
            files = have
        if not files:
            raise FileNotFoundError(f"no .npz shards in {directory}" + (f" with posteriors {posteriors}" if posteriors
                                                                         else ""))
        feats, keys, kms, has, tg, lens, norms, kinds, pis, plps, cids = [], [], [], [], [], [], set(), [], [], [], []
        for f in files:
            z = np.load(f)
            if posteriors is not None:
                pz = np.load(pdir / Path(f).name)
                if len(pz["idx"]) != len(z["feats"]):
                    raise ValueError(f"{f}: {len(z['feats'])} windows, posteriors for {len(pz['idx'])}")
                pis.append(pz["idx"])
                plps.append(pz["lp"])
            norms.add(str(z["norm"]) if "norm" in z.files else "window")
            if balance:
                if "clip_id" not in z.files:
                    raise ValueError(f"{f}: no clip_id, needed for balance")
                cids.append(z["clip_id"])
            feats.append(z["feats"])
            keys.append(z["key"])
            kms.append(z["key_mask"] if "key_mask" in z.files else np.ones_like(z["key"]))   # per-frame mask
            kinds.append(z["kind"].astype(np.int8) if "kind" in z.files else np.zeros(len(z["key"]), np.int8))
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
        self.kind = np.concatenate(kinds)              # 0 full transcription, 1 call only, 2 unlabeled
        if as_kind is not None:
            self.kind[:] = as_kind
        self.has_key = np.concatenate(has)
        self.targets = np.concatenate(tg)
        self.lens = np.concatenate(lens)
        self.offsets = np.concatenate([[0], np.cumsum(self.lens)])
        if posteriors is not None:
            self.post_idx, self.post_lp = np.concatenate(pis), np.concatenate(plps)
        self.last_idx = None                           # the windows of the latest sample()
        self.rng = np.random.default_rng(seed)
        self.p = None                                  # sampling weights (balance), None: uniform
        self.n_recordings = None
        if balance:
            tsv = Path(directory) / "clip_recording.tsv"
            if not tsv.exists():
                raise FileNotFoundError(f"{tsv} (scripts/real_recordings.py) needed for balance")
            rec = dict(line.rstrip("\n").split("\t") for line in open(tsv))
            names = np.array([rec.get(c, "?") for c in np.concatenate(cids)])
            _, inv, cnt = np.unique(names, return_inverse=True, return_counts=True)
            w = cnt[inv].astype(np.float64) ** -balance
            self.p = w / w.sum()
            self.n_recordings = len(cnt)
            share = np.bincount(inv, weights=self.p)
            self.eff_recordings = float(1.0 / (share ** 2).sum())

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
        idx = self.rng.integers(len(self), size=n) if self.p is None else self.rng.choice(len(self), size=n, p=self.p)
        self.last_idx = idx
        f = torch.from_numpy(self.feats[idx].astype(np.float32))
        if f.ndim == 3:
            f = f[:, None]                                                      # [n, C, 801, 3]
        t = [torch.from_numpy(self.targets[self.offsets[i]:self.offsets[i + 1]]) for i in idx]
        return (f, t, torch.from_numpy(self.key[idx].astype(np.float32)), torch.from_numpy(self.has_key[idx]),
                torch.from_numpy(self.key_mask[idx].astype(np.float32)), torch.from_numpy(self.kind[idx].astype(np.int64)))


def mix_batch(batch, pool: RealPool, n_real: int, real_key: bool, key_mask=None, kinds=None, end: int | None = None):
    """Replace rows [end - n_real, end) (default: the last n_real) of a batch (feats, targets, tlen, snr, key,
    snr_frames) with windows from the pool. Returns the batch plus a key-loss mask [B, T'] (0 for pool rows without
    marks or without real_key) and the rows' label kinds [B] (0 full, 1 call only). key_mask / kinds: from a
    previous mix_batch on the same batch (a second pool fills other rows)."""
    feats, targets, tlen, snr = batch[:4]
    B = feats.shape[0]
    end = B if end is None else end
    if key_mask is None:
        key_mask = torch.ones(B, batch[4].shape[1]) if len(batch) > 4 else None
    kinds = torch.zeros(B, dtype=torch.long) if kinds is None else kinds.clone()
    if n_real <= 0:
        return tuple(batch) + (key_mask, kinds)
    keep = end - n_real
    if keep < 0 or end > B:
        raise ValueError(f"rows [{keep}, {end}) do not fit a batch of {B}: reduce --real-frac / --call-frac")
    f, t, k, hk, km, kd = pool.sample(n_real)
    if f.shape[1:] != feats.shape[1:]:          # no silent broadcast of one channel into several
        raise ValueError(f"real windows {tuple(f.shape[1:])} do not match the batch's {tuple(feats.shape[1:])}")
    feats = feats.clone()
    feats[keep:end] = f
    old = list(torch.split(targets, tlen.tolist()))
    parts = old[:keep] + t + old[end:]
    targets = torch.cat(parts)
    tlen = torch.tensor([len(p) for p in parts], dtype=torch.long)
    snr = snr.clone()
    snr[keep:end] = float("nan")
    kinds[keep:end] = kd
    out = [feats, targets, tlen, snr]
    if len(batch) > 4:
        key_mask = key_mask.clone()
        key_t, snr_t = batch[4].clone(), batch[5].clone()
        key_t[keep:end] = k
        snr_t[keep:end] = float("nan")
        key_mask[keep:end] = (hk.float()[:, None] * km if real_key else 0.0)   # frames at mark edges masked
        key_mask[keep:end][kd >= 1] = 0.0                                  # call-only / unlabeled: key unknown
        out += [key_t, snr_t]
        for x in batch[6:]:          # word-completeness targets (trunc_rule): unknown on real rows
            x = x.clone()
            x[keep:end] = float("nan")
            out.append(x)
    return tuple(out) + (key_mask, kinds)


def sampled_posteriors(pool: RealPool):
    """The precomputed teacher targets of the pool's latest sample(): (idx long [n, T, k], lp float32 [n, T, k])."""
    i = pool.last_idx
    return (torch.from_numpy(pool.post_idx[i].astype(np.int64)), torch.from_numpy(pool.post_lp[i].astype(np.float32)))
