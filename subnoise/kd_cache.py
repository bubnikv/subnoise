"""Teacher-output cache for distillation on the simulator stream (train.py --kd-cache-write / --kd-cache).

The C++ stream is deterministic per batch index when its curriculum is fixed per index (SamplerCfg.curriculum_steps),
and the real / unlabeled rows are drawn by seeded pools, so a run with the same data arguments sees the same
batches. A writer run (teacher only, no student) stores per step the teacher's top-k log-probabilities (T = 1) and
its key-down logits; a student run reads them instead of running the teacher (sparse KL, subnoise.kd), checking
each step's batch against the stored row sums of the features.

Layout: DIR/meta.json (the data arguments, the teacher, k), DIR/chunk_NNNNN.npz per CHUNK steps with idx uint8
[S, B, T, k], lp float16 [S, B, T, k], key float16 [S, B, T] (or empty), sums float64 [S, B].
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch

CHUNK = 500
# the arguments that decide the batches (a reader must match the writer on all of them)
DATA_ARGS = ("steps", "batch", "seed", "duration", "n_ant", "curriculum_steps", "sim", "agc_prob", "input_norm",
             "input_repr", "short_win_ms", "edge_prob", "phase_prob", "noise_bed", "noise_bed_prob",
             "broad_text_prob", "trunc_prob", "trunc_rule", "prosign_prob", "prosign_word_prob", "fast_prob",
             "cochannel_prob", "short_prob", "pauses_prob", "empty_prob",
             "farnsworth_prob", "real_data", "real_frac", "real_balance", "real_key", "call_data", "call_frac",
             "kd_data", "kd_frac", "kd_posteriors", "kd_mode", "workers")


def data_args(args) -> dict:
    return {k: getattr(args, k, None) for k in DATA_ARGS}


def row_sums(feats: torch.Tensor) -> np.ndarray:
    """[B, ...] CPU features -> [B] float64 sums (the batch fingerprint)."""
    return feats.reshape(feats.shape[0], -1).double().sum(1).numpy()


class CacheWriter:
    def __init__(self, path: str, args, teacher_path: str, k: int = 8):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        if any(self.dir.glob("chunk_*.npz")):
            raise SystemExit(f"--kd-cache-write: {path} already holds a cache")
        (self.dir / "meta.json").write_text(json.dumps(
            {"data": data_args(args), "teacher": teacher_path, "k": k, "chunk": CHUNK}, indent=1))
        self.k, self.buf, self.c0 = k, [], 0

    def add(self, step: int, t_lp: torch.Tensor, t_key: torch.Tensor | None, sums: np.ndarray):
        from .kd import topk_posteriors
        assert step == self.c0 + len(self.buf), (step, self.c0, len(self.buf))
        i, v = topk_posteriors(t_lp, self.k)
        self.buf.append((i.cpu().numpy(), v.cpu().numpy(),
                         t_key.to(torch.float16).cpu().numpy() if t_key is not None else None, sums))
        if len(self.buf) == CHUNK:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        key = [b[2] for b in self.buf]
        tmp = self.dir / f".chunk_{self.c0 // CHUNK:05d}.npz"
        np.savez(tmp, idx=np.stack([b[0] for b in self.buf]), lp=np.stack([b[1] for b in self.buf]),
                 key=np.stack(key) if key[0] is not None else np.zeros(0, np.float16),
                 sums=np.stack([b[3] for b in self.buf]))
        tmp.rename(self.dir / f"chunk_{self.c0 // CHUNK:05d}.npz")
        self.c0 += len(self.buf)
        self.buf = []


class CacheReader:
    """get(step) -> (idx [B, T, k] long, lp [B, T, k] float16, key [B, T] or None, sums [B]); the next chunk is
    loaded in a background thread."""

    def __init__(self, path: str, args):
        self.dir = Path(path)
        meta = json.loads((self.dir / "meta.json").read_text())
        want, have = data_args(args), meta["data"]
        diff = {k: (have.get(k), want[k]) for k in want if have.get(k) != want[k]}
        if diff:
            raise SystemExit(f"--kd-cache {path}: data arguments differ from the writer's (writer, this run): {diff}")
        self.meta, self.cur, self.cur_c, self.next, self.next_c, self.th = meta, None, -1, None, -1, None

    def _load(self, c):
        f = self.dir / f"chunk_{c:05d}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        return {k: z[k] for k in z.files}

    def _prefetch(self, c):
        def run():
            self.next = self._load(c)
        self.next_c = c
        self.th = threading.Thread(target=run, daemon=True)
        self.th.start()

    def get(self, step: int):
        c, j = divmod(step, CHUNK)
        if c != self.cur_c:
            if self.th is not None and self.next_c == c:
                self.th.join()
                self.cur = self.next
            else:
                self.cur = self._load(c)
            if self.cur is None:
                raise SystemExit(f"--kd-cache: no cached teacher outputs for step {step}")
            self.cur_c = c
            self._prefetch(c + 1)
        z = self.cur
        key = z["key"][j] if z["key"].size else None
        return (torch.from_numpy(z["idx"][j].astype(np.int64)), torch.from_numpy(z["lp"][j]),
                torch.from_numpy(key) if key is not None else None, z["sums"][j])
