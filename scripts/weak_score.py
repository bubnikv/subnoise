"""Weak-station replay scoring (runs/skimmer/weak_preregistered.txt): recall by the referee's SNR for the station, and
spots confirmed by the contest logs that the referee (CW Skimmer) did not spot.

    python -I scripts/weak_score.py --sets rc1m,rc1m4 --models rc1 e04
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
BINS = (("< 10 dB", -99, 10), ("10-20 dB", 10, 20), (">= 20 dB", 20, 999))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--models", nargs="+", default=["rc1", "e04"])
    a = ap.parse_args()
    import spot_policy as sp
    from policy_timed import raw_timed
    from role_score import sign_p
    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    found = collections.defaultdict(set)          # model -> referee (slice, call, kHz) found
    beyond = collections.defaultdict(set)         # model -> (slice, call, kHz bucket) log-confirmed, not in the referee
    snr = {}
    for d in dirs:
        sl = sp.load_slice(d)
        xs = collections.defaultdict(list)
        for x in sl["skim"]:
            if sl["T0"] <= x["t"] <= sl["T1"]:
                xs[(x["call"], round(x["khz"]))].append(x.get("snr") or 0)
        for k, v in xs.items():
            snr[(d.name, *k)] = sorted(v)[len(v) // 2]
        skimcalls = {k[0] for k in xs}
        for m in a.models:
            if m not in sl["recs"][0]["hyp"]:
                continue
            p = sp.Prepared(sl, raw_timed(sl, m), onair)
            keys = {key for c, k, rw, key in p.rows if k >= 2 and not rw}
            found[m] |= {(d.name, *f) for k in keys for f in p.finds[k]}
            beyond[m] |= {(d.name, *k) for k in keys if p.status[k] == "good" and not p.finds[k] and k[0] not in skimcalls}
    print(f"## {a.sets}: {len(dirs)} slices, {len(snr)} referee stations\n")
    print("| referee SNR | stations | " + " | ".join(f"{m} recall" for m in a.models) + " | "
          + " | ".join(f"only {x} / only {y} (p)" for x, y in zip(a.models, a.models[1:])) + " |")
    print("|---|---|" + "---|" * (2 * len(a.models) - 1))
    for name, lo, hi in BINS:
        ks = {k for k, s in snr.items() if lo <= s < hi}
        cells = [f"{100 * len(found[m] & ks) / max(1, len(ks)):.1f} %" for m in a.models]
        pairs = []
        for x, y in zip(a.models, a.models[1:]):
            ox, oy = len((found[x] - found[y]) & ks), len((found[y] - found[x]) & ks)
            pairs.append(f"{ox} / {oy} ({sign_p(ox, oy):.2g})")
        print(f"| {name} | {len(ks)} | " + " | ".join(cells) + " | " + " | ".join(pairs) + " |")
    print("\nSpots confirmed by the contest logs, not spotted by the referee at all (stations the referee missed):\n")
    for m in a.models:
        print(f"- {m}: {len(beyond[m])}")
    for x, y in zip(a.models, a.models[1:]):
        ox, oy = len(beyond[x] - beyond[y]), len(beyond[y] - beyond[x])
        print(f"- only {x} {ox}, only {y} {oy} (p = {sign_p(ox, oy):.2g})")


if __name__ == "__main__":
    main()
