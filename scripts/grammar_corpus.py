"""Grammar corpus (docs/GRAMMAR_BEAM.md step 2) from OK1HRA's CW word dumps (IonoSpotter datalog cut per hour:
words-cw/YYYYMMDDHH.zip, <session>/words-cw.wtap + words-<band>.map; e04's words, local data). Confident words only
(every character's posterior >= --min-cp), per channel in time order; a gap > --turn-s starts a new turn.

Writes (local only, never committed): <out>/corpus_stats.json (counts: words, classes, class bigrams per hour kind,
top non-call words, tokens after NAME / OP / QTH / NR / WX / RIG / ANT) and <out>/turns_<kind>.txt.gz (the turns'
text, one a line) for the grammar tables.

    python -I scripts/grammar_corpus.py --every 3 --out /mnt/data/subnoise/derived/grammar/corpus
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
WORDS = Path("/mnt/data/subnoise/ok1hra/words-cw")
CALL_RE = re.compile(r"^(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,4}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?$")
REPORT_RE = re.compile(r"^[1-5E][1-9N][0-9N]$")
CONTEXT = ("NAME", "OP", "QTH", "NR", "WX", "RIG", "ANT", "PWR", "TEMP", "AGE", "HR", "IS")


def word_class(w: str, proc: set[str]) -> str:
    if w in proc:
        return "PROC"
    if REPORT_RE.match(w):
        return "REPORT"
    if w.isdigit():
        return "NUM"
    if CALL_RE.match(w):
        return "CALL"
    return "OTHER"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--every", type=int, default=1, help="every n-th hour (sampling)")
    ap.add_argument("--min-cp", type=float, default=0.9)
    ap.add_argument("--turn-s", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from build_grammar import PROC
    proc = set(PROC)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hours = sorted(p for p in WORDS.glob("??????????.zip"))[::a.every]
    words = collections.Counter()
    cls = collections.defaultdict(collections.Counter)             # kind -> class counts
    big = collections.defaultdict(collections.Counter)             # kind -> (prev class, class)
    after = collections.defaultdict(collections.Counter)           # context word -> next token
    nword = collections.Counter()
    kept = collections.Counter()
    fh = {k: gzip.open(out / f"turns_{k}.txt.gz", "wt") for k in ("contest", "casual")}
    for hp in hours:
        try:
            z = zipfile.ZipFile(hp)
        except zipfile.BadZipFile:
            continue
        recs = []
        for name in z.namelist():
            if not name.endswith("words-cw.wtap"):
                continue
            sess = name.rsplit("/", 1)[0]
            tmap = {}
            for mname in z.namelist():
                if mname.startswith(sess + "/words-") and mname.endswith(".map"):
                    for l in z.read(mname).decode(errors="replace").splitlines():
                        f = l.split()
                        if len(f) >= 5:
                            tmap[f[4]] = (int(f[1]) / 1e6, f[2])
            for l in z.read(name).decode(errors="replace").splitlines():
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                t = tmap.get(str(r.get("id")))
                if t is None:
                    continue
                nword["all"] += 1
                w = r.get("w", "")
                if not w or min(r.get("cp") or [0]) < a.min_cp:
                    recs.append((t[1], round(r.get("fhz", 0) / 50), t[0], None))   # an unsure word breaks bigrams
                    continue
                kept["all"] += 1
                recs.append((t[1], round(r.get("fhz", 0) / 50), t[0], w))
        if not recs:
            continue
        toks = [w for *_, w in recs if w]
        kind = "contest" if sum(w in ("TEST", "5NN") for w in toks) > 0.01 * max(1, len(toks)) else "casual"
        nword[kind] += len(toks)
        recs.sort(key=lambda x: (x[0], x[1], x[2]))
        turn, prev_key, prev_t = [], None, None
        for ch, fb, t, w in recs + [(None, None, 1e18, None)]:
            key = (ch, fb)
            if key != prev_key or prev_t is None or t - prev_t > a.turn_s:
                if turn:
                    fh[kind].write(" ".join(x or "?" for x in turn) + "\n")
                    pc = "BOS"
                    for i, x in enumerate(turn):
                        if x is None:
                            pc = "BOS"
                            continue
                        c = word_class(x, proc)
                        cls[kind][c] += 1
                        big[kind][(pc, c)] += 1
                        pc = c
                        if c == "OTHER":
                            words[x] += 1
                        if x in CONTEXT and i + 1 < len(turn) and turn[i + 1]:
                            after[x][turn[i + 1]] += 1
                turn = []
            turn.append(w)
            prev_key, prev_t = key, t
        print(f"{hp.name}: {len(recs)} words, {kind}", flush=True)
    for f in fh.values():
        f.close()
    stats = dict(hours=len(hours), words=dict(nword), confident=dict(kept),
                 classes={k: dict(v) for k, v in cls.items()},
                 bigrams={k: {f"{p} {c}": n for (p, c), n in v.most_common()} for k, v in big.items()},
                 top_other=words.most_common(400), after={k: v.most_common(60) for k, v in after.items()})
    (out / "corpus_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("hours", "words", "confident", "classes")}, indent=1))


if __name__ == "__main__":
    main()
