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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--step", type=int, default=1, choices=(1,))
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
