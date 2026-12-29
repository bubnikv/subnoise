"""Merge a model's blind contest replay into the earlier slices and score the fixed policy points.

    python -I scripts/replay_merge_score.py --new tj --base s2 --out s3 [--slices 20m_1615 ...]

runs/skimmer/<new>_<slice>/decodes.jsonl (one model, the same transmissions: detection is deterministic) is joined
to runs/skimmer/<base>_<slice>/decodes.jsonl by (t0, kHz) into runs/skimmer/<out>_<slice> (the base's summary.md
header kept); the three policy points of runs/skimmer/s2_report_points.txt (current; precision: known call 2
transmissions, others 3; recall: known call 1 transmission + rival suppression, others 4) and the raw reading are
scored with scripts/spot_policy.py's referees on the report slices and on all 8, per model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
TUNE = ["20m_1615", "20m_0800", "80m_0200", "40m_0500"]       # runs/skimmer/s2_split.txt (pre-registered 26 Dec)
REPORT = ["20m_0854", "15m_1400", "160m_0300", "20m_1635"]


def merge(new, base, out, sl):
    b = [json.loads(l) for l in open(SK / f"{base}_{sl}" / "decodes.jsonl")]
    n = {(round(r["t0"], 3), round(r["khz"], 3)): r["hyp"] for r in map(json.loads, open(SK / f"{new}_{sl}" / "decodes.jsonl"))}
    miss = 0
    for r in b:
        h = n.get((round(r["t0"], 3), round(r["khz"], 3)))
        if h is None:
            miss += 1
            continue
        r["hyp"].update(h)
    if miss or len(n) != len(b):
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
    a = ap.parse_args()
    import spot_policy as sp
    dirs = {sl: merge(a.new, a.base, a.out, sl) if a.new else SK / f"{a.base}_{sl}" for sl in TUNE + REPORT}
    slices = {sl: sp.load_slice(d) for sl, d in dirs.items()}
    onair = sp.OnAir()
    logged = sp.known_calls(1, 10**9)
    points = [("raw (every call-shaped token)", (1, 1, False, frozenset())),
              ("current (2 tx, rivals)", (2, 2, True, frozenset())),
              ("precision (known 2 tx, else 3)", (3, 2, False, logged)),
              ("recall (known 1 tx + rivals, else 4)", (4, 1, True, logged))]
    models = sorted({m for s in slices.values() for m in s["recs"][0]["hyp"]})
    for label, group in (("report slices", REPORT), ("all 8 slices", TUNE + REPORT)):
        print(f"## {label}\n")
        for m in models:
            prep = {sl: sp.Prepared(slices[sl], sp.raw_spots(slices[sl], m), onair) for sl in group}
            for name, p in points:
                print(f"{m:12s} {name:38s} {sp.fmt(sp.total(prep[sl].score(*p) for sl in group))}")
        print()


if __name__ == "__main__":
    main()
