"""Compare eval-bench results (runs/eval/<name>.csv, written by scripts/eval_bench.py) side by side.

    python scripts/compare_runs.py e04 run2 run3 [--ref run2]

Prints SNR500 at payload CER 10 % for every condition and run, the top-SNR floor, and per group the
mean difference of each run against --ref (default: the second name).
"""
import argparse
import collections
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from subnoise.eval.score import crossing  # noqa: E402


def load(name):
    d = collections.OrderedDict()
    with open(ROOT / "runs/eval" / f"{name}.csv") as f:
        for r in csv.DictReader(f):
            d.setdefault((r["group"], r["condition"]), []).append(
                (float(r["snr500_db"]), int(r["payload_errors"]) / int(r["payload_chars"])))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--ref")
    a = ap.parse_args()
    ref = a.ref or (a.names[1] if len(a.names) > 1 else a.names[0])
    data = {n: load(n) for n in a.names}
    keys = [k for k in data[a.names[-1]] if all(k in d for d in data.values())]
    w = max(8, *(len(n) + 1 for n in a.names))
    print("SNR500 (dB) at payload CER 10 %; floor = CER at the top SNR")
    print(f"{'condition':36s}" + "".join(f"{n:>{w}s}" for n in a.names) + " | floors")
    diffs = collections.defaultdict(lambda: collections.defaultdict(list))
    group = None
    for k in keys:
        if k[0] != group:
            group = k[0]
            print(f"[{group}]")
        x = {n: crossing(sorted(d[k]), 0.10) for n, d in data.items()}
        fl = {n: sorted(d[k])[-1][1] for n, d in data.items()}
        print(f"  {k[1]:34s}" + "".join(f"{x[n]:{w}.1f}" for n in a.names) + " | " +
              " ".join(f"{100 * fl[n]:.2f}%" for n in a.names))
        for n in a.names:
            if n != ref and not math.isnan(x[n]) and not math.isnan(x[ref]):
                diffs[n][group].append(x[n] - x[ref])
    print(f"\nmean SNR500 difference at 10 % against {ref} (dB; negative = better), conditions where both cross:")
    for n, g in diffs.items():
        allv = [v for vs in g.values() for v in vs]
        print(f"  {n:12s} " + "  ".join(f"{gr} {sum(v) / len(v):+.2f}" for gr, v in g.items()) +
              f"  | all {sum(allv) / len(allv):+.2f} (n={len(allv)})")


if __name__ == "__main__":
    main()
