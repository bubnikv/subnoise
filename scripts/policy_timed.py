"""Time-resolved reads for the replay's spot policy (runs/offair/callfind_preregistered.txt D). The detector joins a
station's transmissions across gaps < 6 s, so a contest run is one long transmission and the current point counts all
its reads as one. "timed" estimates each read's time inside its transmission from its character offset in the
despaced text and applies the same policy (>= 2 reads in different 3 s buckets within +-1 kHz, no more-read rival).

    python -I scripts/policy_timed.py --sets rc1m,rc1m4 --sign rc1 e04 --sign rc1 m1b_1p
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"


def spots_timed(h: str, f_hz: float, t0: float, t1: float):
    """spots_of(h, f_hz, t0) with each spot's time moved to its place in the transmission."""
    from skimmer_replay import spots_of
    sp = spots_of(h, f_hz, t0)
    if not sp or t1 <= t0:
        return sp
    from eval_offair import norm
    d = norm(h).replace(" ", "")
    nxt = collections.defaultdict(int)
    out = []
    for c, f, _ in sp:
        p = d.find(c, nxt[c])
        if p < 0:
            p = max(0, d.find(c))
        nxt[c] = p + 1
        out.append((c, f, t0 + (p + len(c) / 2) / max(1, len(d)) * (t1 - t0)))
    return out


def raw_timed(sl, model):
    sp = []
    for r in sl["recs"]:
        h = r["hyp"].get(model)
        if h:
            sp += spots_timed(h, r["khz"] * 1e3, r["t0"], r["t1"])
    return sp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--clean", type=int, default=0, help="off-contest referee cleaned by RBN consensus (scripts/rbn_clean.py)")
    ap.add_argument("--sign", nargs=2, action="append", default=[], metavar=("A", "B"))
    a = ap.parse_args()
    import spot_policy as sp
    sp.CLEAN = a.clean
    from role_score import sign_p
    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    models = None
    tot = collections.defaultdict(collections.Counter)
    found = collections.defaultdict(set)
    hours, nskim = 0.0, 0
    for d in dirs:
        sl = sp.load_slice(d)
        ms = sorted(sl["recs"][0]["hyp"])
        models = ms if models is None else [m for m in models if m in ms]
        hours += (sl["T1"] - sl["T0"]) / 3600
        for m in ms:
            for point, raw in (("current", sp.raw_spots(sl, m)), ("timed", raw_timed(sl, m))):
                p = sp.Prepared(sl, raw, onair)
                if m == ms[0] and point == "current":
                    nskim += p.nskim
                keys = {key for c, k, rw, key in p.rows if k >= 2 and not rw}
                t = tot[(m, point)]
                t["spots"] += len(keys)
                t["good"] += sum(p.status[k] == "good" for k in keys)
                t["false"] += sum(p.status[k] == "false" for k in keys)
                t["bust"] += sum(p.status[k] == "bust" for k in keys)
                found[(m, point)] |= {(d.name, *f) for k in keys for f in p.finds[k]}
    print(f"## {a.sets}: {len(dirs)} slices, {hours:.2f} h, {nskim} referee calls\n")
    print("| model | point | recall | spots | confirmed | false / h | busts / h |")
    print("|---|---|---|---|---|---|---|")
    for m in models:
        for point in ("current", "timed"):
            t = tot[(m, point)]
            print(f"| {m} | {point} | {len(found[(m, point)])}/{nskim} ({100 * len(found[(m, point)]) / max(1, nskim):.1f} %)"
                  f" | {t['spots']} | {t['good']} | {t['false'] / hours:.0f} | {t['bust'] / hours:.0f} |")
    print()
    for x, y in a.sign:
        for point in ("current", "timed"):
            fx, fy = found[(x, point)], found[(y, point)]
            ox, oy = len(fx - fy), len(fy - fx)
            print(f"- {point}: {x} vs {y}: found only by {x} {ox}, only by {y} {oy} (p = {sign_p(ox, oy):.3g})")
    print()


if __name__ == "__main__":
    main()
