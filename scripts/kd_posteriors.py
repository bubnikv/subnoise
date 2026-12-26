"""Precompute a teacher's posteriors for a shard directory (the distillation pool): train.py --kd-posteriors TAG.

    python -I scripts/kd_posteriors.py --teacher checkpoints/q7_t256s/best.pt \
        --data /mnt/data/subnoise/derived/ok1hra_unl_r [--tag q7_t256s] [--topk 8] [--device cuda]

For each shard <stem>.npz of --data, writes <data>/post-<tag>/<stem>.npz: idx uint8 [N, 401, k] and lp float16
[N, 401, k], the teacher's k most likely classes per output frame and their log-probabilities (T = 1); the
temperature is applied in training (subnoise.kd.sparse_kd_rows). 401 x 8 x 3 bytes = 9.6 KB a window (300k windows:
2.9 GB, in memory during training). Shards already done are skipped, so it is rerun as the pool grows. The
teacher runs exactly as an online teacher would (eval mode, its own attention band; bf16 autocast on CUDA).
A teacher sees the window in full, so its posteriors need not be causal.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_teacher(path: str, device: str):
    import torch
    from subnoise.config import ModelConfig
    from subnoise.model import NarrowConformer
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["cfg"].items()
                         if k in ModelConfig.__dataclass_fields__})
    m = NarrowConformer(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), cfg


def posteriors(model, feats: np.ndarray, device: str, k: int, batch: int):
    """feats float16 [N, (C,) 801, 3] -> (idx uint8 [N, T, k], lp float16 [N, T, k])."""
    import torch
    from subnoise.kd import topk_posteriors
    idx, lp = [], []
    with torch.no_grad():
        for a in range(0, len(feats), batch):
            x = torch.from_numpy(feats[a:a + batch].astype(np.float32))
            if x.ndim == 3:
                x = x[:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(x.to(device))
            i, v = topk_posteriors(out, k)
            idx.append(i.cpu().numpy())
            lp.append(v.cpu().numpy())
    return np.concatenate(idx), np.concatenate(lp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True, help="shard directory (*.npz)")
    ap.add_argument("--tag", default=None, help="name of the posterior set (default: the checkpoint's directory)")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    tag = a.tag or Path(a.teacher).resolve().parent.name
    out_dir = Path(a.data) / f"post-{tag}"
    out_dir.mkdir(exist_ok=True)
    model, cfg = load_teacher(a.teacher, a.device)
    sha = hashlib.sha256(Path(a.teacher).read_bytes()).hexdigest()[:16]
    about = out_dir / "teacher.json"
    if about.exists():
        prev = json.loads(about.read_text())
        if prev["sha"] != sha or prev["topk"] != a.topk:
            sys.exit(f"{out_dir} holds posteriors of another teacher or k ({prev}); choose another --tag")
    else:
        about.write_text(json.dumps({"teacher": str(a.teacher), "sha": sha, "topk": a.topk,
                                     "input_norm": cfg.input_norm, "in_channels": cfg.in_channels}) + "\n")
    n_tot, t0 = 0, time.time()
    for f in sorted(Path(a.data).glob("*.npz")):
        out = out_dir / f.name
        if out.exists():
            continue
        z = np.load(f)
        norm = str(z["norm"]) if "norm" in z.files else "window"
        if norm != cfg.input_norm:
            sys.exit(f"{f}: {norm} shards, the teacher reads {cfg.input_norm}")
        idx, lp = posteriors(model, z["feats"], a.device, a.topk, a.batch)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, idx=idx, lp=lp)
        os.replace(tmp, out)                      # a shard is either complete or absent
        n_tot += len(idx)
        print(f"{f.name}: {len(idx)} windows ({n_tot / (time.time() - t0):.1f} windows/s)", flush=True)
    print(f"{n_tot} windows -> {out_dir}")


if __name__ == "__main__":
    main()
