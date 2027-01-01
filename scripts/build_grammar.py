"""Grammar tables for libdcwt's grammar beam (docs/GRAMMAR_BEAM.md; format in engine/kernel/stream/dcwt.c dcwg_load).

Step 1 (--step 1): word classes from fixed lists (procedure words and common CW abbreviations), a neutral class bigram
with a NONWORD penalty, optional dictionary tiers (A MASTER.SCP, B Club Log SCP minus A) and weights. Step 2 (corpus
classes and bigram) follows. The tables hold dictionary contents (local data, other people's terms): they are written
to /mnt/data/subnoise/derived/grammar and never committed.

    python -I scripts/build_grammar.py --step 1 --lw 1 --mu 2 --delta 2 --dicts --out /mnt/data/subnoise/derived/grammar/g1.txt
"""
from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
DICTS = Path("/mnt/data/subnoise/dicts")

PROC = """CQ TEST DE QRZ QRZ? TU K KN BK R RR AR SK UP DN QSY QRL QRL? AGN PSE NR 73 GL GM GA GE GN TNX TKS TX
FB OM YL ES UR HR RST NAME QTH WX RIG ANT PWR W CFM QSL QSO DX CW BT HW HW? CPY CUL SRI OK NIL CL QRS QRQ QRM QRN QSB
ALL EE E""".split()
WORDS = """THE AND IS IN MY TO FOR ON AT OF AS BUT ALSO HERE THANKS THANK YOU GOOD MORNING EVENING NIGHT DAY
VERY NICE HOPE SEE AGAIN BEST REGARDS WARM COLD SUNNY CLOUDY RAIN SNOW TEMP DIPOLE YAGI VERTICAL BEAM LOOP WATTS
DIRECT BURO LOTW EQSL OP POTA SOTA WWFF IOTA SKCC CWT FOC CWOPS HI""".split()


def load_scp(path: Path) -> set[str]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", errors="replace") as f:
        return {l.strip().upper() for l in f if l.strip() and l[0] not in "#!"}


GLUED_MARKERS = ("CQCQ", "CQCQCQ", "CQDE", "CQCQDE", "CQCQCQDE", "CQDX", "CQTEST", "TESTDE", "CQPOTA", "CQSOTA",
                 "CQWWFF", "CQSKCC", "CQCWT", "CQFD", "CQNA", "CQSS", "QRZDE", "TUDE", "DEDE")
SHORT_OK = {"OM", "UR", "HR", "ES", "FB", "GM", "GE", "GA", "GN", "CU", "VY", "WX", "OP", "DR", "OK", "SN", "NW",
            "AL", "ED", "JO", "BO", "CY", "DX", "HI", "QRP", "AGE"}


def _word_ok(w: str) -> bool:
    import re
    from eval_falsetext import CALL_RE
    return bool(re.fullmatch(r"[A-Z]{2,12}", w)) and not CALL_RE.match(w) and (len(w) >= 3 or w in SHORT_OK)


def step2_words(corpus: Path):
    """Names (SKCC, CWops rosters; N1MM call histories' Name column), towns (SKCC; the corpus's words after QTH / NR),
    frequent multi-letter corpus words, glued CQ markers. -> (proc set, word set, info)."""
    import collections
    import csv
    import json
    names, towns = collections.Counter(), collections.Counter()
    with open(DICTS / "skcc/skccdata.txt", errors="replace") as f:
        for r in csv.DictReader(f, delimiter="|"):
            names[(r.get("NAME") or "").strip().upper()] += 1
            towns[(r.get("QTH") or "").strip().upper()] += 1
    rows = list(csv.reader(open(DICTS / "cwops/roster.csv", errors="replace")))
    hi = next((i for i, r in enumerate(rows) if "Callsign" in r), None)
    if hi is not None:
        ni = next((j for j, c in enumerate(rows[hi]) if c.strip().lower().startswith("first")), None)
        for r in rows[hi + 1:]:
            if ni is not None and ni < len(r):
                names[r[ni].strip().upper()] += 1
    for fp in (DICTS / "n1mm_callhistory/files").glob("*.txt"):
        cols = None
        for l in open(fp, errors="replace"):
            if l.startswith("!!Order!!"):
                cols = [c.strip().lower() for c in l.strip().split(",")]
                continue
            if l.startswith("#") or cols is None or "name" not in cols:
                continue
            f = l.rstrip("\n").split(",")
            k = cols.index("name")
            if k < len(f):
                names[f[k].strip().upper()] += 1
    corpus_words = collections.Counter()
    if corpus.exists():
        st = json.loads(corpus.read_text())
        for w, n in st.get("top_other", []):
            corpus_words[w] = n
        for ctx, tgt in (("OP", names), ("NAME", names), ("QTH", towns), ("NR", towns)):
            for w, n in st.get("after", {}).get(ctx, []):
                tgt[w] += 10 * n                               # heard on the air in that context
    nm = {w for w, n in names.items() if n >= 2 and _word_ok(w)}
    tw = {w for w, n in towns.items() if n >= 2 and _word_ok(w)}
    cw = {w for w, n in corpus_words.items() if n >= 20 and _word_ok(w) and len(w) >= 3}
    info = f"names {len(nm)}, towns {len(tw)}, corpus words {len(cw)}"
    return set(GLUED_MARKERS), nm | tw | cw, info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--step", type=int, default=1, choices=(1, 2))
    ap.add_argument("--corpus", default="/mnt/data/subnoise/derived/grammar/corpus/corpus_stats.json")
    ap.add_argument("--lw", type=float, default=1.0, help="grammar weight (class bigram)")
    ap.add_argument("--lb", type=float, default=0.0, help="per-word boundary bonus (nats)")
    ap.add_argument("--nonword", type=float, default=-4.0, help="log-score of a NONWORD (before lw)")
    ap.add_argument("--mu", type=float, default=0.0, help="memory bonus for a call read lately on the track (nats)")
    ap.add_argument("--delta", type=float, default=2.0, help="cap of a call's priors per word (nats)")
    ap.add_argument("--dicts", action="store_true", help="dictionary tiers A (MASTER.SCP) and B (Club Log)")
    ap.add_argument("--tier-a", type=float, default=1.0)
    ap.add_argument("--tier-b", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    classes = ("BOS", "PROC", "REPORT", "NUM", "CALL", "WORD", "NONWORD")
    lines = [f"# grammar step {a.step} (scripts/build_grammar.py)", f"lw {a.lw}", f"lb {a.lb}", f"mu {a.mu}",
             f"delta {a.delta}", "prune 12"]
    for x in classes:
        lines.append(f"bigram {x} NONWORD {a.nonword}")
    lines += [f"proc {w}" for w in PROC] + [f"word {w}" for w in WORDS]
    if a.step >= 2:
        proc2, words2, info = step2_words(Path(a.corpus))
        lines += [f"proc {w}" for w in sorted(proc2 - set(PROC))]
        lines += [f"word {w}" for w in sorted(words2 - set(WORDS) - set(PROC) - proc2)]
        lines[0] += " | " + info
    if a.dicts:
        lines += [f"tier A {a.tier_a}", f"tier B {a.tier_b}"]
        A = load_scp(DICTS / "master_scp/MASTER.SCP")
        B = load_scp(DICTS / "clublog_scp/clublog.scp.gz") - A
        lines += [f"dict A {c}" for c in sorted(A) if 0 < len(c) <= 24 and " " not in c]
        lines += [f"dict B {c}" for c in sorted(B) if 0 < len(c) <= 24 and " " not in c]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    print(f"{out}: {len(lines)} lines")


if __name__ == "__main__":
    main()
