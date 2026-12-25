"""Farnsworth spacing study: decoded text of bench overs (farnsworth group + a normal control group) per model.

    python -I scripts/fw_spacing.py --models run8=checkpoints/run8/best.pt run16_fw=checkpoints/run16_fw/last.pt \
        --groups farnsworth speed --min-snr 5 --out runs/fwspace/v1

Writes predictions.jsonl (group, condition, snr, ref, hyp per model) and prints strict CER, CER without spaces
and the space ratio (spaces decoded / spaces in the reference) per group and model: whether a model's
Farnsworth errors are spacing only (a decoder-side fix can repair them) or letters too.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["farnsworth", "speed"])
    ap.add_argument("--min-snr", type=float, default=5.0)
    ap.add_argument("--overs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import eval_bench as eb
    import decode_wav as dw
    from subnoise.eval.decoder import Decoder
    from subnoise.eval.overs import snr500_amplitude
    from subnoise.eval.score import lev
    from subnoise.eval.stitch import StitchCfg
    sel = [i for i, c in enumerate(eb.CONDS) if c.group in a.groups]
    jobs = [(i, s) for i in sel for s in range(max(1, round(a.overs * eb.CONDS[i].overs_scale)))]
    decs = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        decs[name] = Decoder(dw.load_model(path, None).eval(), device="cpu", stitch=StitchCfg())
    os.makedirs(a.out, exist_ok=True)
    rows = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for ci, seed, S, N, pay, ref, G in pool.imap_unordered(eb.render_job, jobs, chunksize=2):
            c = eb.CONDS[ci]
            snrs = [s for s in c.snrs if s >= a.min_snr]
            mags = [np.abs(eb.combine((snr500_amplitude(s) * S + N).astype(np.complex64), G, "ant0")).astype(np.float32)
                    for s in snrs]
            hyps = {m: d.decode_many(mags, [c.fixed_bin] * len(mags)) for m, d in decs.items()}
            for k, s in enumerate(snrs):
                rows.append({"group": c.group, "condition": c.label, "seed": seed, "snr": s, "ref": ref,
                             "hyp": {m: hyps[m][k] for m in decs}})
    with open(Path(a.out) / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tot = collections.defaultdict(collections.Counter)
    for r in rows:
        g = r["group"] if r["group"] != "farnsworth" else f"farnsworth {r['condition']}"
        ref = " ".join(r["ref"].split())
        tot[g]["n"] += len(ref)
        tot[g]["ns"] += len(ref.replace(" ", ""))
        tot[g]["sp"] += ref.count(" ")
        for m, h in r["hyp"].items():
            h = " ".join(h.split())
            tot[g][m] += lev(ref, h)
            tot[g][m + "_ns"] += lev(ref.replace(" ", ""), h.replace(" ", ""))
            tot[g][m + "_sp"] += h.count(" ")
    lines = [f"# Farnsworth spacing ({a.out}, SNR >= {a.min_snr} dB)\n",
             "strict CER / CER without spaces / spaces decoded per reference space\n",
             "| group | " + " | ".join(decs) + " |", "|---|" + "---|" * len(decs)]
    for g in sorted(tot):
        t = tot[g]
        lines.append(f"| {g} | " + " | ".join(f"{100 * t[m] / t['n']:.1f} % / {100 * t[m + '_ns'] / t['ns']:.1f} % / "
                                             f"{t[m + '_sp'] / max(1, t['sp']):.2f}x" for m in decs) + " |")
    text = "\n".join(lines)
    print(text)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
