"""Real cut clips scored under the truncation rule: cw-morse1 runs as cut (eval_offair --pad 0), the reference trimmed
by the rule using the clip's annotated marks (annotations.sqlite) and its dit (dit_ms, else 1.2 / WPM).

    python -I scripts/edge_tests/real_rule.py runs/offair/test_cut_label:e04 runs/offair/q7_q7_m1b_test_pad0_label:q7_m1b

Rule: the first (last) symbol of the clip is dropped from the reference when its first (last) mark is less than
2 dits from the clip's start (end): the audio cannot show that it is a whole character. Prosigns scored as letter
pairs (eval_offair.norm_prosigns). Reported: CER against the rule's reference, the share of clips whose reference
lost a symbol at the start / end, and per decoder how often it printed the dropped symbol anyway.

Finding (27 Dec): cw-morse1 cut its clips about one dit from the first and last mark (test: median 51 ms of audio
before the first mark, 52 ms after the last, median dit 50 ms), so under the rule every clip's first and last symbol
is undecidable; the CER against the rule's reference is then dominated by those two symbols on short clips, and
the informative number is how often a decoder printed them anyway.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def symbols(text: str) -> list[str]:
    """The reference's symbols in order (characters and prosign tags; spaces as ' ')."""
    out = []
    for tok in re.findall(r"<[A-Za-z]+>|\s+|.", (text or "").upper()):
        out.append(" " if tok.isspace() else tok)
    return out


def main():
    from eval_offair import DATA, norm_prosigns
    from subnoise.eval.score import lev
    db = sqlite3.connect(f"file:{DATA.parent / 'annotations.sqlite'}?mode=ro", uri=True)
    runs = [s.rsplit(":", 1) for s in sys.argv[1:]]
    rows = [{json.loads(l)["clip_id"]: json.loads(l) for l in open(Path(d) / "predictions.jsonl")} for d, _ in runs]
    ids = sorted(set.intersection(*(set(r) for r in rows)))
    info = {}
    for cid in ids:
        c = db.execute("select id, start_s, end_s, dit_ms, character_wpm from clips where clip_id=?", (cid,)).fetchone()
        if not c:
            continue
        m = db.execute("select min(start_us), max(end_us) from marks where clip=?", (c[0],)).fetchone()
        if m[0] is None:
            continue
        dit = (c[3] / 1000.0) if c[3] else (1.2 / c[4] if c[4] else None)
        if not dit:
            continue
        info[cid] = (m[0] * 1e-6 / dit, (c[2] - c[1] - m[1] * 1e-6) / dit)    # lead, tail in dits
    keep = [i for i in ids if i in info]
    ref_rule, cut_s, cut_e, dropped_first, dropped_last = {}, 0, 0, {}, {}
    for cid in keep:
        sym = symbols(rows[0][cid]["ref"])
        while sym and sym[0] == " ":
            sym.pop(0)
        while sym and sym[-1] == " ":
            sym.pop()
        lead, tail = info[cid]
        first = last = None
        if lead < 2 and sym:
            first = sym.pop(0)
            cut_s += 1
        if tail < 2 and sym:
            last = sym.pop()
            cut_e += 1
        ref_rule[cid] = (norm_prosigns("".join(sym)), first, last)
    print(f"{len(keep)} clips with marks; the rule drops the first symbol in {100 * cut_s / len(keep):.0f} %, the last "
          f"in {100 * cut_e / len(keep):.0f} % (lead / tail < 2 dits)")
    print("| decoder | CER, reference as reviewed | CER, reference by the rule | dropped first symbol printed | "
          "dropped last symbol printed |")
    print("|---|---|---|---|---|")
    for (d, m), r in zip(runs, rows):
        e0 = n0 = e1 = n1 = 0
        pf = nf = pl = nl = 0
        for cid in keep:
            h = norm_prosigns(r[cid]["hyp"][m])
            full = norm_prosigns(r[cid]["ref"])
            rr, first, last = ref_rule[cid]
            e0 += lev(full, h); n0 += len(full)
            e1 += lev(rr, h); n1 += max(1, len(rr))
            if first and first.strip():
                nf += 1
                pf += h.startswith(norm_prosigns(first)) and not rr.startswith(norm_prosigns(first))
            if last and last.strip():
                nl += 1
                pl += h.endswith(norm_prosigns(last)) and not rr.endswith(norm_prosigns(last))
        print(f"| {m} | {100 * e0 / n0:.2f} % | {100 * e1 / n1:.2f} % | {100 * pf / max(1, nf):.0f} % | "
              f"{100 * pl / max(1, nl):.0f} % |")


if __name__ == "__main__":
    main()
