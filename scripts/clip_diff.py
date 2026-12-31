"""Where one model's off-air gain over others comes from: paired per-clip errors (eval_offair predictions) broken down
by pack, SNR, speed, reference length and character class, the edit types, character confusions, and the clips that
differ most.

    python -I scripts/clip_diff.py --split validation \
        --model new=runs/offair/op_q7_mr96_rc1t1_validation:q7_mr96_rc1t1_rel \
        --model ref1=runs/offair/opseeds_validation:q7_m1b_rc1t1_rel --model ref2=runs/offair/op_s2_validation:q7_m1b_rc1t1_s2_rel
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def ops(ref: str, hyp: str):
    """Levenshtein alignment -> [(op, ref_char, hyp_char)], op in sub / del / ins (matches left out)."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                out.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            out.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            out.append(("ins", "", hyp[j - 1]))
            j -= 1
    return out


def cls(ch: str) -> str:
    return "space" if ch == " " else "digit" if ch.isdigit() else "letter" if ch.isalpha() else "punct"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", required=True, metavar="NAME=DIR:KEY",
                    help="the first is the new model, the rest its references")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--split", default="")
    a = ap.parse_args()
    from eval_offair import norm_prosigns as norm
    from eval_falsetext import CALL_RE
    models = []
    preds = {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        d, key = rest.rsplit(":", 1)
        models.append(name)
        preds[name] = {}
        for l in open(Path(d) / "predictions.jsonl"):
            r = json.loads(l)
            if key in r["hyp"]:
                preds[name][r["clip_id"]] = (r, r["hyp"][key])
    common = sorted(set.intersection(*[set(p) for p in preds.values()]))
    rows = []
    for cid in common:
        r = preds[models[0]][cid][0]
        ref = norm(r["ref"])
        row = dict(id=cid, pack=r["pack"], snr=r["snr"], wpm=r["wpm"], ref=ref, n=len(ref), err={}, hyp={}, ops={})
        for m in models:
            h = norm(preds[m][cid][1])
            o = ops(ref, h)
            row["err"][m], row["hyp"][m], row["ops"][m] = len(o), h, o
        rows.append(row)
    new, refs = models[0], models[1:]
    N = sum(r["n"] for r in rows)
    print(f"## {a.split} {len(rows)} clips, {N} reference characters; new = {new}, references = {', '.join(refs)}\n")

    def table(title, key_fn, order=None):
        g = collections.defaultdict(list)
        for r in rows:
            g[key_fn(r)].append(r)
        keys = order or sorted(g)
        print(f"### by {title}\n")
        print("| " + title + " | clips | chars | " + " | ".join(f"{m} CER" for m in models) + " | "
              + " | ".join(f"{new} - {x} (errors)" for x in refs) + " |")
        print("|---|---|---|" + "---|" * (len(models) + len(refs)))
        for k in keys:
            b = g.get(k)
            if not b:
                continue
            n = sum(r["n"] for r in b) or 1
            e = {m: sum(r["err"][m] for r in b) for m in models}
            print(f"| {k} | {len(b)} | {n} | " + " | ".join(f"{100 * e[m] / n:.2f} %" for m in models) + " | "
                  + " | ".join(f"{e[new] - e[x]:+d}" for x in refs) + " |")
        print()

    table("pack", lambda r: r["pack"])
    snr_bins = [(-99, 0), (0, 5), (5, 10), (10, 20), (20, 99)]
    table("SNR (dB)", lambda r: "unknown" if r["snr"] is None else
          next(f"{lo}..{hi}" for lo, hi in snr_bins if lo <= r["snr"] < hi),
          [f"{lo}..{hi}" for lo, hi in snr_bins] + ["unknown"])
    wpm_bins = [(0, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 99)]
    table("WPM", lambda r: "unknown" if r["wpm"] is None else
          next(f"{lo}..{hi}" for lo, hi in wpm_bins if lo <= r["wpm"] < hi),
          [f"{lo}..{hi}" for lo, hi in wpm_bins] + ["unknown"])
    len_bins = [(0, 5), (5, 15), (15, 40), (40, 9999)]
    table("reference length", lambda r: next(f"{lo}..{hi}" for lo, hi in len_bins if lo <= r["n"] < hi),
          [f"{lo}..{hi}" for lo, hi in len_bins])

    print("### edit types (errors)\n")
    print("| edit | ref char class | " + " | ".join(models) + " |")
    print("|---|---|" + "---|" * len(models))
    cnt = {m: collections.Counter() for m in models}
    for r in rows:
        for m in models:
            for op, x, y in r["ops"][m]:
                cnt[m][(op, cls(x or y))] += 1
    for k in sorted(set().union(*[set(c) for c in cnt.values()])):
        print(f"| {k[0]} | {k[1]} | " + " | ".join(str(cnt[m][k]) for m in models) + " |")
    print()

    print("### most frequent substitutions (ref -> hyp)\n")
    sub = {m: collections.Counter((x, y) for r in rows for op, x, y in r["ops"][m] if op == "sub") for m in models}
    top = [k for k, _ in (sum(sub.values(), collections.Counter())).most_common(15)]
    print("| ref -> hyp | " + " | ".join(models) + " |")
    print("|---|" + "---|" * len(models))
    for k in top:
        print(f"| {k[0]} -> {k[1]} | " + " | ".join(str(sub[m][k]) for m in models) + " |")
    print()

    print("### call-shaped reference tokens read exactly\n")
    tot = 0
    ok = collections.Counter()
    for r in rows:
        for tok in r["ref"].split():
            if CALL_RE.match(tok):
                tot += 1
                for m in models:
                    ok[m] += tok in r["hyp"][m].split()
    print(", ".join(f"{m} {ok[m]}/{tot} ({100 * ok[m] / max(1, tot):.1f} %)" for m in models) + "\n")

    print(f"### the {a.top} clips that differ most (new errors minus the references' mean)\n")
    diff = sorted(rows, key=lambda r: r["err"][new] - sum(r["err"][x] for x in refs) / len(refs))
    for title, lst in (("new better", diff[:a.top]), ("new worse", diff[::-1][:a.top])):
        print(f"#### {title}\n")
        for r in lst:
            d = r["err"][new] - sum(r["err"][x] for x in refs) / len(refs)
            if (title == "new better" and d >= 0) or (title == "new worse" and d <= 0):
                break
            print(f"- {r['id']} ({r['pack']}, SNR {r['snr']}, {r['wpm']} WPM, {d:+.1f}): ref `{r['ref'][:80]}`")
            for m in models:
                print(f"  - {m} ({r['err'][m]}): `{r['hyp'][m][:80]}`")
        print()


if __name__ == "__main__":
    main()
