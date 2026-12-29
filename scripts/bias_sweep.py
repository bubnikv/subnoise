"""Decode-time calibration sweep: one model, several (space_bias, blank_bias) points, the model run once per clip.

    python -I scripts/bias_sweep.py --ckpt checkpoints/X/best.pt --name X --split validation --exclude-train-recordings \
        --out runs/offair/bias_valclean_X [--spb -1 -0.5 0 0.5 1 1.5] [--blb -1 -0.5 0]

Runs scripts/eval_offair.py (--pad 1 --tune label) with one model spec per grid point (X_s<spb>_b<blb>; the point
0,0 is named X and decodes exactly as before) while Decoder._run is memoised by the tiles' bytes, so the network
runs once per window and only the stitcher's greedy read repeats. Compare with scripts/offair_compare.py.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def memoise_run():
    from subnoise.eval import decoder as dec
    orig = dec.Decoder._run
    cache: dict = {}

    def _run(self, tiles, with_key=False):
        h = hashlib.sha1()
        for t in tiles:
            h.update(str(t.shape).encode())
            h.update(t.tobytes())
        key = (id(self.model), with_key, h.digest())
        if key not in cache:
            if len(cache) > 256:
                cache.clear()
            cache[key] = orig(self, tiles, with_key)
        return cache[key]
    dec.Decoder._run = _run


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--exclude-train-recordings", action="store_true")
    ap.add_argument("--spb", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ap.add_argument("--blb", type=float, nargs="+", default=[0.0])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--opts", default="", help="decoder options added to every point, e.g. wgate=0.5,wctx=3")
    a = ap.parse_args()
    specs = []
    for s in a.spb:
        for b in a.blb:
            o = ([f"spb={s:g}", f"blb={b:g}"] if s or b else []) + ([a.opts] if a.opts else [])
            nm = a.name + (f"_s{s:g}_b{b:g}" if s or b else "") + ("_g" if a.opts else "")
            specs.append(f"{nm}={a.ckpt}" + ("@" + ",".join(o) if o else ""))
    memoise_run()
    import eval_offair as eo
    sys.argv = ["eval_offair.py", "--split", a.split, "--pad", "1", "--tune", "label", "--threads", str(a.threads),
                "--out", a.out, "--models", *specs] + \
        (["--exclude-train-recordings"] if a.exclude_train_recordings else []) + \
        (["--limit", str(a.limit)] if a.limit else [])
    eo.main()


if __name__ == "__main__":
    main()
