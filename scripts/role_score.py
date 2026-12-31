"""Role-aware replay scoring (runs/skimmer/role_preregistered.txt): the referees (CW Skimmer, RBN) and IonoSpotter
publish only the station holding the frequency, so a spot point that keeps only calls read in a holder context
(after CQ / TEST / QRZ / DE / TU) is compared with the current policy point, which also spots callers.

    python -I scripts/role_score.py --sets rc1m,rc1m4 --sign rc1 m1b_1p --sign rc1 e04

A set name is the prefix of runs/skimmer/<set>_<slice> directories (every such directory is used).
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
HOLD = {"CQ", "TEST", "QRZ", "QRZ?", "DE", "TU"}
GLUE = ("CQCQCQDE", "CQCQDE", "CQDE", "CQCQ", "TEST", "CQ", "QRZ", "DE", "TU")
REP = re.compile(r"^(5NN|599|ENN)")


def roles(text: str, call: str) -> tuple[int, int]:
    """(holder, caller) evidence counts of `call` in one transmission's text."""
    w = text.split()
    hold = call_ = 0
    prev_hold = False
    for i, x in enumerate(w):
        glued = x != call and x.endswith(call) and x[:-len(call)] in GLUE
        if x != call and not glued:
            prev_hold = False
            continue
        p = w[i - 1] if i > 0 else ""
        p2 = w[i - 2] if i > 1 else ""
        n = w[i + 1] if i + 1 < len(w) else ""
        h = glued or p in HOLD or p2 in ("CQ", "TEST") or (p == call and prev_hold)
        c = bool(REP.match(n)) or n in ("R", "RR") and i + 2 >= len(w) or p in ("R", "RR")
        hold += h
        call_ += c and not h
        prev_hold = h
    return hold, call_


def callish(t: str) -> bool:
    return 3 <= len(t) <= 10 and any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t) and not REP.match(t)


MARK = {"CQ", "TEST", "QRZ", "QRZ?"}


def roles_v2(text: str, call: str) -> tuple[int, int]:
    """v2 (role_preregistered.txt): the nearest call-shaped token on either side of a CQ / TEST / QRZ marker within 3
    tokens, or right after TU / DE, or glued to a marker, or a repeat right after a counted one."""
    w = text.split()
    held = set()
    for i, x in enumerate(w):
        if x in MARK:
            for rng in (range(i + 1, min(len(w), i + 4)), range(i - 1, max(-1, i - 4), -1)):
                for j in rng:
                    if w[j] in MARK or w[j] == "DE":
                        continue
                    if callish(w[j]):
                        held.add(j)
                        break
        elif x in ("TU", "DE") and i + 1 < len(w) and callish(w[i + 1]):
            held.add(i + 1)
    hold = call_ = 0
    prev_hold = False
    for i, x in enumerate(w):
        glued = x != call and x.endswith(call) and x[:-len(call)] in GLUE
        if x != call and not glued:
            prev_hold = False
            continue
        p = w[i - 1] if i > 0 else ""
        n = w[i + 1] if i + 1 < len(w) else ""
        h = glued or i in held or (p == call and prev_hold)
        c = bool(REP.match(n)) or n in ("R", "RR") and i + 2 >= len(w) or p in ("R", "RR")
        hold += h
        call_ += c and not h
        prev_hold = h
    return hold, call_


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True, help="comma-separated set prefixes")
    ap.add_argument("--sign", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--rule", choices=("v1", "v2"), default="v1", help="holder evidence rule (role_preregistered.txt)")
    a = ap.parse_args()
    import spot_policy as sp
    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    models = None
    tot = collections.defaultdict(collections.Counter)
    found = collections.defaultdict(set)        # (model, point) -> referee keys found
    hours = 0.0
    nskim = 0
    for d in dirs:
        sl = sp.load_slice(d)
        ms = sorted(sl["recs"][0]["hyp"])
        models = ms if models is None else [m for m in models if m in ms]
        hours += (sl["T1"] - sl["T0"]) / 3600
        for m in ms:
            p = sp.Prepared(sl, sp.raw_spots(sl, m), onair)
            if m == ms[0]:
                nskim += p.nskim
            cur = {key for c, k, rw, key in p.rows if k >= 2 and not rw}
            ev = {}
            for key in cur:
                h = c = 0
                for r in sl["recs"]:
                    t = r["hyp"].get(m)
                    if t and abs(r["khz"] - key[1]) <= 1.0 and key[0] in t.replace(" ", ""):
                        hh, cc = (roles_v2 if a.rule == "v2" else roles)(t, key[0])
                        h += hh
                        c += cc
                ev[key] = (h, c)
            hold = {k for k in cur if ev[k][0] >= 1 and ev[k][0] >= 2 * ev[k][1]}
            for point, keys in (("current", cur), ("holder", hold)):
                t = tot[(m, point)]
                t["spots"] += len(keys)
                t["false"] += sum(p.status[k] != "good" for k in keys)
                t["good"] += sum(p.status[k] == "good" for k in keys)
                found[(m, point)] |= {(d.name, *f) for k in keys for f in p.finds[k]}
    print(f"## {a.sets} (rule {a.rule}): {len(dirs)} slices, {hours:.2f} h, {nskim} referee calls\n")
    print("| model | point | recall | spots | confirmed | false / h | confirmed kept | false removed |")
    print("|---|---|---|---|---|---|---|---|")
    for m in models:
        for point in ("current", "holder"):
            t, c0 = tot[(m, point)], tot[(m, "current")]
            print(f"| {m} | {point} | {len(found[(m, point)])}/{nskim} ({100 * len(found[(m, point)]) / max(1, nskim):.0f} %) "
                  f"| {t['spots']} | {t['good']} | {t['false'] / hours:.0f} | {100 * t['good'] / max(1, c0['good']):.0f} % "
                  f"| {100 * (1 - t['false'] / max(1, c0['false'])):.0f} % |")
    print()
    for x, y in a.sign:
        for point in ("current", "holder"):
            fx, fy = found[(x, point)], found[(y, point)]
            ox, oy = len(fx - fy), len(fy - fx)
            ax, ay = tot[(x, point)]["false"] / hours, tot[(y, point)]["false"] / hours
            print(f"- {point}: {x} vs {y}: found only by {x} {ox}, only by {y} {oy} (p = {sign_p(ox, oy):.3g}); "
                  f"false / h {ax:.0f} vs {ay:.0f} ({100 * (ax / max(ay, 1e-9) - 1):+.0f} %)")
    print()


if __name__ == "__main__":
    main()
