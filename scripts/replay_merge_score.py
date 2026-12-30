"""Merge a model's blind contest replay into the earlier slices and score the fixed policy points.

    python -I scripts/replay_merge_score.py --new tj --base s2 --out s3 [--slices 20m_1615 ...]

runs/skimmer/<new>_<slice>/decodes.jsonl (one model, the same transmissions: detection is deterministic) is joined
to runs/skimmer/<base>_<slice>/decodes.jsonl by (t0, t1, kHz) into runs/skimmer/<out>_<slice> (the base's summary.md
header kept); the three policy points of runs/skimmer/s2_report_points.txt (current; precision: known call 2
transmissions, others 3; recall: known call 1 transmission + rival suppression, others 4) and the raw reading are
scored with scripts/spot_policy.py's referees on the report slices and on all 8, per model.
--base s4: the 13 slices of runs/skimmer/s4_preregistered.txt (all report) instead of s2's 8.
--sign A B: the pre-registered paired test (runs/skimmer/s3_preregistered.txt): over all 8 slices at the current
policy, the CW Skimmer (call, kHz) found by exactly one of the two models, exact two-sided sign test, with both
models' false spots per hour.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
TUNE = ["20m_1615", "20m_0800", "80m_0200", "40m_0500"]       # runs/skimmer/s2_split.txt (pre-registered 26 Dec)
REPORT = ["20m_0854", "15m_1400", "160m_0300", "20m_1635"]
S4 = ["20m_0630", "20m_1030", "20m_1230", "20m_1430", "40m_0130", "40m_0830", "40m_1330", "40m_1730", "40m_2134",
      "80m_0030", "80m_0130", "160m_0340", "15m_1440"]   # runs/skimmer/s4_preregistered.txt: all report slices


def merge(new, base, out, sl):
    b = [json.loads(l) for l in open(SK / f"{base}_{sl}" / "decodes.jsonl")]
    key = lambda r: (round(r["t0"], 3), round(r["t1"], 3), round(r["khz"], 3))       # noqa: E731
    nl = [json.loads(l) for l in open(SK / f"{new}_{sl}" / "decodes.jsonl")]
    n = {key(r): r["hyp"] for r in nl}     # (a key shared by two transmissions: detection is deterministic, both
                                           # decodes are of the same audio, so either hypothesis is the same)
    miss = 0
    for r in b:
        h = n.get(key(r))
        if h is None:
            miss += 1
            continue
        r["hyp"].update(h)
    if miss or len(nl) != len(b):
        raise SystemExit(f"{sl}: {miss} unmatched of {len(b)} (new {len(n)}): not the same transmissions")
    d = SK / f"{out}_{sl}"
    d.mkdir(exist_ok=True)
    with open(d / "decodes.jsonl", "w") as f:
        for r in b:
            f.write(json.dumps(r) + "\n")
    head = (SK / f"{base}_{sl}" / "summary.md").read_text().splitlines()[0]
    (d / "summary.md").write_text(head + f"\n(merged: {base}_{sl} + {new}_{sl}, same transmissions)\n")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", default=None, help="omit: score the base slices as they are")
    ap.add_argument("--base", default="s2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sign", nargs=2, metavar=("A", "B"), default=None, help="paired sign test of two models")
    a = ap.parse_args()
    import spot_policy as sp
    bases = a.base.split(",")
    if a.new and len(bases) > 1:
        raise SystemExit("--new merges into one base")
    dirs, groups = {}, []
    for b in bases:     # a base holds the s4 set if its first s4 slice exists, else the s2 set
        s4 = (SK / f"{b}_{S4[0]}").is_dir()
        names = S4 if s4 else TUNE + REPORT
        groups += [(f"{b}: all 13 s4 slices (report)", S4)] if s4 else \
            [(f"{b}: report slices", REPORT), (f"{b}: all 8 slices", TUNE + REPORT)]
        dirs.update({sl: merge(a.new, b, a.out, sl) if a.new else SK / f"{b}_{sl}" for sl in names})
    names = list(dirs)
    if len(bases) > 1:
        groups.append((f"all {len(names)} slices", names))
    slices = {sl: sp.load_slice(d) for sl, d in dirs.items()}
    onair = sp.OnAir()
    logged = sp.known_calls(1, 10**9)
    points = [("raw (every call-shaped token)", (1, 1, False, frozenset())),
              ("current (2 tx, rivals)", (2, 2, True, frozenset())),
              ("precision (known 2 tx, else 3)", (3, 2, False, logged)),
              ("recall (known 1 tx + rivals, else 4)", (4, 1, True, logged))]
    models = sorted({m for s in slices.values() for m in s["recs"][0]["hyp"]})
    for label, group in groups:
        print(f"## {label}\n")
        for m in models:
            prep = {sl: sp.Prepared(slices[sl], sp.raw_spots(slices[sl], m), onair) for sl in group}
            for name, p in points:
                print(f"{m:12s} {name:38s} {sp.fmt(sp.total(prep[sl].score(*p) for sl in group))}")
        print()
    if a.sign:
        sign_test(a.sign, slices, onair, sp, names)


def found_at(prep, min_tx, min_tx_known, rivals, known):
    """The CW Skimmer keys a policy point finds (spot_policy.Prepared.score's filter)."""
    keys = {key for c, k, rw, key in prep.rows if k >= (min_tx_known if c in known else min_tx) and not (rivals and rw)}
    return set().union(*[prep.finds[k] for k in keys]) if keys else set()


def sign_test(models, slices, onair, sp, names):
    cur = (2, 2, True, frozenset())
    only = [0, 0]
    false = [0, 0]
    hours = 0.0
    for sl in names:
        preps = [sp.Prepared(slices[sl], sp.raw_spots(slices[sl], m), onair) for m in models]
        f = [found_at(p, *cur) for p in preps]
        only[0] += len(f[0] - f[1])
        only[1] += len(f[1] - f[0])
        for i, p in enumerate(preps):
            false[i] += p.score(*cur)["false"]
        hours += preps[0].hours
    n, k = sum(only), min(only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    fa, fb = false[0] / hours, false[1] / hours
    print(f"## sign test, current policy, {len(names)} slices ({hours:.2f} h)\n")
    print(f"Skimmer calls found only by {models[0]}: {only[0]}, only by {models[1]}: {only[1]}, p = {p:.3g}")
    print(f"false spots/h: {models[0]} {fa:.0f}, {models[1]} {fb:.0f} ({100 * (fa / max(fb, 1e-9) - 1):+.0f} %)")
    better = lambda i: only[i] > only[1 - i] and p < 0.05 and false[i] <= 1.10 * false[1 - i]   # noqa: E731
    v = f"{models[0]} BETTER" if better(0) else f"{models[0]} WORSE" if better(1) else "LEVEL"
    print(f"verdict (pre-registered): {v}")


if __name__ == "__main__":
    main()
