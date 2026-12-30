"""Exact readings per call on the blind contest replay: the decoder-level quantity IonoSpotter's extractor turns into
spots (docs/OK1HRA_IONOSPOTTER_NOTES_2026-12-30.md: an out-of-dictionary call needs >= 3 exact readings; spot rates
by reading count 2 / 3-4 / 5-9 / 10+), independent of any spot policy.

    python -I scripts/replay_reads.py --base s3,s4 --models e04 m1b_1p tj_1p

Truth: CW Skimmer's (call, kHz) in each slice (as spot_policy's recall). Per truth key and model:
- exact readings = transmissions (start times >= 3 s apart, as spot_policy) within +-1 kHz whose joined text has the
  call as a call-shaped token (skimmer_replay.spots_of, despace on);
- one-edit readings = the same for tokens one edit from the call (busted readings).
Split by the known-call list (scp_2005_2025.tsv, the MASTER.SCP stand-in). Paired comparison of the first model
against each other: keys where one model has more exact readings (two-sided sign test), and keys crossing the
3-reading bar (Dan's out-of-dictionary rule) only for one of the two.
Caveat: the truth is CW Skimmer's, which itself uses a call dictionary (calls it could not read are missing).
"""
from __future__ import annotations

import argparse
import collections
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10**9, "10+")]


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="s3,s4", help="comma-separated slice sets (replay_merge_score's bases)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--slices", nargs="+", default=None, help="only these slices (e.g. 20m_0854 15m_1400)")
    a = ap.parse_args()
    import spot_policy as sp
    from replay_merge_score import REPORT, S4, TUNE
    from spot_policy import one_edit
    known = sp.known_calls(1, 10**9)
    dirs = []
    for b in a.base.split(","):
        names = S4 if (SK / f"{b}_{S4[0]}").is_dir() else TUNE + REPORT
        if a.slices:
            names = [n for n in a.slices if (SK / f"{b}_{n}").is_dir()]
        dirs += [SK / f"{b}_{sl}" for sl in names]
    reads = {m: {} for m in a.models}        # model -> truth key -> (exact, one-edit)
    info = {}                                # truth key -> CW Skimmer's (SNR dB, WPM) of one spot
    for d in dirs:
        sl = sp.load_slice(d)
        tsp = [x for x in sl["skim"] if sl["T0"] <= x["t"] <= sl["T1"]]
        truth = {(x["call"], round(x["khz"])) for x in tsp}
        for x in tsp:
            info[(d.name.split("_", 1)[1], x["call"], round(x["khz"]))] = (x["snr"], x["wpm"])
        for m in a.models:
            toks = sp.raw_spots(sl, m)
            for c, kb in truth:
                ex, ed = set(), set()
                for tok, f, t in toks:
                    if abs(f / 1e3 - kb) > 1.0:
                        continue
                    if tok == c:
                        ex.add(round(t / 3))
                    elif one_edit(tok, c):
                        ed.add(round(t / 3))
                reads[m][(d.name.split("_", 1)[1], c, kb)] = (len(ex), len(ed))
    keys = sorted(reads[a.models[0]])
    for split, sel in (("all", lambda c: True), ("known (in the list)", lambda c: c in known),
                       ("unknown (not in the list)", lambda c: c not in known)):
        ks = [k for k in keys if sel(k[1])]
        if not ks:
            continue
        print(f"## {split}: {len(ks)} CW Skimmer calls, {len(dirs)} slices\n")
        print("| model | " + " | ".join(f"{b[2]} reads" for b in BUCKETS) + " | mean exact | mean busted | >= 3 |")
        print("|---|" + "---|" * (len(BUCKETS) + 3))
        for m in a.models:
            ex = [reads[m][k][0] for k in ks]
            cnt = [sum(lo <= e <= hi for e in ex) for lo, hi, _ in BUCKETS]
            print(f"| {m} | " + " | ".join(f"{100 * c / len(ks):.0f} %" for c in cnt) +
                  f" | {sum(ex) / len(ks):.2f} | {sum(reads[m][k][1] for k in ks) / len(ks):.2f} | "
                  f"{100 * sum(e >= 3 for e in ex) / len(ks):.0f} % |")
        print()
        m0 = a.models[0]
        for m in a.models[1:]:
            more = sum(reads[m0][k][0] > reads[m][k][0] for k in ks)
            less = sum(reads[m0][k][0] < reads[m][k][0] for k in ks)
            up = sum(reads[m0][k][0] >= 3 > reads[m][k][0] for k in ks)
            dn = sum(reads[m][k][0] >= 3 > reads[m0][k][0] for k in ks)
            print(f"- {m0} vs {m}: more exact readings on {more} calls, fewer on {less} (p = {sign_p(more, less):.3g}); "
                  f">= 3 readings only for {m0} {up}, only for {m} {dn} (p = {sign_p(up, dn):.3g})")
        print()
    m0 = a.models[0]
    for label, idx, bins in (("CW Skimmer SNR (dB)", 0, [(-99, 9), (10, 19), (20, 29), (30, 99)]),
                             ("CW Skimmer WPM", 1, [(0, 22), (23, 27), (28, 32), (33, 37), (38, 99)])):
        print(f"## by {label}: mean exact readings per call (calls)\n")
        print("| bin | calls | " + " | ".join(a.models) + " | " +
              " | ".join(f"{m0} more / fewer vs {m}" for m in a.models[1:]) + " |")
        print("|---|---|" + "---|" * (2 * len(a.models) - 1))
        for lo, hi in bins:
            ks = [k for k in keys if lo <= info[k][idx] <= hi]
            if not ks:
                continue
            cells = [f"{sum(reads[m][k][0] for k in ks) / len(ks):.2f}" for m in a.models]
            pairs = []
            for m in a.models[1:]:
                more = sum(reads[m0][k][0] > reads[m][k][0] for k in ks)
                less = sum(reads[m0][k][0] < reads[m][k][0] for k in ks)
                pairs.append(f"{more} / {less} (p {sign_p(more, less):.2g})")
            print(f"| {lo}-{hi} | {len(ks)} | " + " | ".join(cells) + " | " + " | ".join(pairs) + " |")
        print()


if __name__ == "__main__":
    main()
