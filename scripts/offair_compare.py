"""Paired comparison of off-air runs: CER difference between models on the same clips, with a bootstrap interval.

    python -I scripts/offair_compare.py runs/offair/q7_q7_m1b_test_pad1_label:q7_m1b \
        runs/offair/q7_q7_m1b_kd256_test_pad1_label:q7_m1b_kd256 [more run:model ...] [--boot 2000]

The first run:model is the baseline. Clips are matched by clip_id. The interval resamples blocks of --block
consecutive clips of one recording (neighbouring clips share operator, band and noise; the cw-morse1 test split is
only 3 recordings, too few to resample themselves), 95 % percentile bootstrap of the character-weighted CER
difference. A difference whose interval excludes 0 is more than clip-sampling noise; seed-to-seed spread (a
second training run) is a separate, often larger, source of variation.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load(spec: str):
    run, _, model = spec.rpartition(":")
    rows = {}
    for line in open(Path(run) / "predictions.jsonl"):
        r = json.loads(line)
        rows[r["clip_id"]] = r
    model = model or next(iter(next(iter(rows.values()))["hyp"]))
    return model, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run_dir:model (the first is the baseline)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=25, help="consecutive clips of a recording per resampling unit")
    ap.add_argument("--prosigns", action="store_true",
                    help="prosigns scored as their letters (reference tags and decoders' tokens: eval_offair.norm_prosigns); "
                         "default: deleted from both, as before")
    ap.add_argument("--no-spaces", action="store_true",
                    help="letters only (spaces removed from reference and output): many cw-morse1 references follow the "
                         "sender's timing inside words and calls ('W7 G KF'), so spacing differences are partly the "
                         "reference's convention")
    a = ap.parse_args()
    from eval_offair import norm, norm_prosigns
    if a.prosigns:
        norm = norm_prosigns       # noqa: F811
    from subnoise.eval.score import lev
    sets = [load(s) for s in a.runs]
    common = set.intersection(*(set(r) for _, r in sets))
    base_rows = sets[0][1]
    ids = [i for i in base_rows if i in common]                  # the run's order: consecutive clips per recording
    seen = collections.Counter()
    groups = collections.defaultdict(list)
    for k, i in enumerate(ids):
        rec = base_rows[i].get("recording") or "?"
        groups[(rec, seen[rec] // a.block)].append(k)
        seen[rec] += 1
    gidx = list(groups.values())
    sq = (lambda t: t.replace(" ", "")) if a.no_spaces else (lambda t: t)       # noqa: E731
    refs = [sq(norm(base_rows[i]["ref"])) for i in ids]
    n_ch = np.array([len(r) for r in refs], float)
    errs = []
    for model, rows in sets:
        errs.append(np.array([lev(refs[k], sq(norm(rows[i]["hyp"][model]))) for k, i in enumerate(ids)], float))
    rng = np.random.default_rng(a.seed)
    G = len(gidx)
    gl = [np.array(g) for g in gidx]
    ch_g = np.array([n_ch[g].sum() for g in gl])
    err_g = [np.array([e[g].sum() for g in gl]) for e in errs]
    print(f"{len(ids)} common clips, {len(seen)} recordings in {G} blocks, {int(n_ch.sum())} characters; baseline {sets[0][0]} "
          f"({a.runs[0].rpartition(':')[0]})")
    print(f"  {sets[0][0]:24s} CER {100 * errs[0].sum() / n_ch.sum():5.2f} %")
    for (model, _), e, eg, spec in zip(sets[1:], errs[1:], err_g[1:], a.runs[1:]):
        d = 100 * (e.sum() - errs[0].sum()) / n_ch.sum()
        bs = np.empty(a.boot)
        for b in range(a.boot):
            pick = rng.integers(0, G, G)
            bs[b] = 100 * (eg[pick].sum() - err_g[0][pick].sum()) / ch_g[pick].sum()
        lo, hi = np.percentile(bs, [2.5, 97.5])
        better = (e < errs[0]).sum()
        worse = (e > errs[0]).sum()
        verdict = "better" if hi < 0 else "worse" if lo > 0 else "not separable"
        print(f"  {model:24s} CER {100 * e.sum() / n_ch.sum():5.2f} %  diff {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  "
              f"clips better / worse {better} / {worse}  -> {verdict}")


if __name__ == "__main__":
    main()
