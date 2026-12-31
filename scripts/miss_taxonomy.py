"""Why the replay misses a referee's call: every referee call (CW Skimmer on the contest slices, European RBN on the
archive slices) that a model's timed spot policy does not find, classified from the model's own decodes near it.

Classes, first match wins (near = transmissions within 0.15 kHz of the referee's frequency, wide = within 1 kHz):
- no transmission: nothing detected within 1 kHz;
- off line: transmissions within 1 kHz but none within 0.15 kHz;
- read, rival lost: read exactly in >= 2 timed buckets, removed by a more-read one-edit rival;
- read once: read exactly, in one timed bucket only;
- glued: inside a longer token (lost word space: "OK1ABCTEST");
- torn: the despaced text holds it but no token does ("OK1 ABC");
- one edit / two edits: the closest call-shaped token near it is 1 / 2 edits away (a bust or near read);
- unread: none of the above (nothing call-like close to it).

    python -I scripts/miss_taxonomy.py --sets rc1m,rc1m4 --models rc1 e04
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
CLASSES = ("no transmission", "off line", "read, rival lost", "read once", "glued", "torn", "one edit", "two edits",
           "unread")


def classify(call, khz, recs, model, found_calls_kb):
    from clip_diff import ops
    from eval_falsetext import CALL_RE
    from eval_offair import norm
    from policy_timed import spots_timed
    from subnoise.eval.score import lev
    wide = [r for r in recs if abs(r["khz"] - khz) <= 1.0 and r["hyp"].get(model)]
    if not wide:
        return "no transmission", None
    near = [r for r in wide if abs(r["khz"] - khz) <= 0.15]
    if not near:
        return "off line", None
    buckets = {round(t / 3) for r in wide for c, _, t in spots_timed(r["hyp"][model], r["khz"] * 1e3, r["t0"], r["t1"])
               if c == call}
    if len(buckets) >= 2:
        return "read, rival lost", None
    if buckets:
        return "read once", None
    toks = [t for r in near for t in norm(r["hyp"][model]).split()]
    if any(call in t and t != call for t in toks):
        return "glued", None
    if any(call in norm(r["hyp"][model]).replace(" ", "") for r in near):
        return "torn", None
    cands = [t for t in toks if CALL_RE.match(t)]
    if cands:
        best = min(cands, key=lambda t: lev(call, t))
        d = lev(call, best)
        if d == 1:
            return "one edit", ops(call, best)
        if d == 2:
            return "two edits", ops(call, best)
    return "unread", None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--models", nargs="+", default=["rc1", "e04"])
    a = ap.parse_args()
    import spot_policy as sp
    from policy_timed import raw_timed
    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    cls = {m: collections.Counter() for m in a.models}
    by_snr = {m: collections.defaultdict(collections.Counter) for m in a.models}
    subs = {m: collections.Counter() for m in a.models}
    edits = {m: collections.Counter() for m in a.models}
    examples = {m: collections.defaultdict(list) for m in a.models}
    ncalls = 0
    for d in dirs:
        sl = sp.load_slice(d)
        skim = [x for x in sl["skim"] if sl["T0"] <= x["t"] <= sl["T1"]]
        ref_keys = {}
        for x in skim:                                   # one entry per (call, kHz): its median frequency and SNR
            ref_keys.setdefault((x["call"], round(x["khz"])), []).append(x)
        ncalls += len(ref_keys)
        for m in a.models:
            if m not in sl["recs"][0]["hyp"]:
                continue
            p = sp.Prepared(sl, raw_timed(sl, m), onair)
            keys = {key for c, k, rw, key in p.rows if k >= 2 and not rw}
            found = set().union(*[p.finds[k] for k in keys]) if keys else set()
            for key, xs in ref_keys.items():
                snr = sorted(x.get("snr") or 0 for x in xs)[len(xs) // 2]
                sb = "< 10" if snr < 10 else "10..20" if snr < 20 else ">= 20"
                if key in found:
                    by_snr[m][sb]["found"] += 1
                    continue
                khz = sorted(x["khz"] for x in xs)[len(xs) // 2]
                c, o = classify(key[0], khz, sl["recs"], m, keys)
                cls[m][c] += 1
                by_snr[m][sb][c] += 1
                if o:
                    for op, x, y in o:
                        edits[m][op] += 1
                        if op == "sub":
                            subs[m][(x, y)] += 1
                if len(examples[m][c]) < 6:
                    near = [r for r in sl["recs"] if abs(r["khz"] - khz) <= 0.15 and r["hyp"].get(m)]
                    examples[m][c].append((key[0], snr, near[0]["hyp"][m][:70] if near else ""))
    print(f"## {a.sets}: {len(dirs)} slices, {ncalls} referee calls; models {', '.join(a.models)} (timed policy)\n")
    print("| class | " + " | ".join(a.models) + " |")
    print("|---|" + "---|" * len(a.models))
    for c in CLASSES:
        print(f"| {c} | " + " | ".join(f"{cls[m][c]} ({100 * cls[m][c] / max(1, ncalls):.1f} %)" for m in a.models) + " |")
    print(f"| **missed** | " + " | ".join(f"{sum(cls[m].values())} ({100 * sum(cls[m].values()) / max(1, ncalls):.1f} %)"
                                        for m in a.models) + " |\n")
    for m in a.models:
        print(f"### {m}: by the referee's SNR (dB)\n")
        print("| SNR | calls | found | " + " | ".join(CLASSES) + " |")
        print("|---|---|---|" + "---|" * len(CLASSES))
        for sb in ("< 10", "10..20", ">= 20"):
            t = by_snr[m][sb]
            n = sum(t.values())
            if n:
                print(f"| {sb} | {n} | {100 * t['found'] / n:.0f} % | " + " | ".join(f"{100 * t[c] / n:.0f} %" for c in CLASSES) + " |")
        print()
        print(f"edits in one / two-edit misses: " + ", ".join(f"{k} {v}" for k, v in edits[m].most_common()) + "\n")
        print("substitutions (true -> read): " + ", ".join(f"{x}->{y} {v}" for (x, y), v in subs[m].most_common(20)) + "\n")
        for c in CLASSES:
            if examples[m][c]:
                print(f"- {c}: " + "; ".join(f"{k} ({s} dB): `{h}`" for k, s, h in examples[m][c][:4]))
        print()


if __name__ == "__main__":
    main()
