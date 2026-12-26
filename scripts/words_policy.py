"""Spot policies on IonoSpotter's own live CW words (OK1HRA's hourly word logs; local data only).

    python -I scripts/words_policy.py --hours 2026120908 2026121019 ... [--all-days H1,H2]

Each words-cw/<YYYYMMDDHH>.zip holds every word e04 (IonoSpotter CW v4) handed to the station's extractors in that
hour, with per-character posteriors (words-cw.wtap), word times / channels / frequencies (words-<band>.map), the
RBN feed for the hour + 30 min (rbn.txt) and the station's spots (spots.tsv). This applies spot_policy.py's
policies to e04's words over many hours (ordinary days, not the contest):
- spots: call-shaped words (eval_falsetext.CALL_RE; the raw reading, not the station's FIX correction);
- policy: transmissions (3 s buckets) a call was read in within +-1 kHz in the hour, rival suppression, the known-
  call list (CQ WW logs 2005-2025), and (new here) the word's weakest character posterior;
- referee: RBN only (a spot is confirmed if RBN spotted the call within +-1 kHz and -5 / +30 min); bust = one edit
  from such an RBN call; the rest unconfirmed (false, or real but not on RBN: compare policies relatively).
The station's own CW spots (its extractor) are scored the same way for reference.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
WORDS = Path("/mnt/data/subnoise/ok1hra/words-cw")
RBN_RE = re.compile(r"DX de (\S+):\s+([\d.]+)\s+(\S+)\s+CW\s")


def load_hour(path: Path):
    from eval_falsetext import CALL_RE
    z = zipfile.ZipFile(path)
    names = z.namelist()
    where = {}
    for n in names:
        if re.search(r"/words-\w+\.map$", n):
            for ln in z.read(n).decode(errors="replace").splitlines():
                f = ln.split()
                if len(f) == 5:
                    where[(n.rsplit("/", 1)[0], int(f[4]))] = (int(f[1]) / 1e6, float(f[3]))
    spots = []
    for n in names:
        if not n.endswith("words-cw.wtap"):
            continue
        sess = n.rsplit("/", 1)[0]
        with z.open(n) as fh:
            for raw in fh:
                ln = raw.decode(errors="replace")
                i = ln.find('"w":"')
                if i < 0:
                    continue
                w = ln[i + 5:ln.find('"', i + 5)]
                if not CALL_RE.match(w):
                    continue
                d = json.loads(ln)
                tw = where.get((sess, d["id"]))
                if tw is None:
                    continue
                spots.append((w, tw[1], tw[0], min(d["cp"]) if d.get("cp") else 0.0))
    rbn = []
    for n in names:
        if n.endswith("rbn.txt"):
            for ln in z.read(n).decode(errors="replace").splitlines():
                t, _, rest = ln.partition("\t")
                m = RBN_RE.search(rest)
                if m and t.isdigit():
                    rbn.append((m.group(3), float(m.group(2)), int(t) / 1e3))
    station = []
    for n in names:
        if n.endswith("spots.tsv"):
            for ln in z.read(n).decode(errors="replace").splitlines():
                f = ln.split("\t")
                if len(f) > 7 and f[3] == "CW" and f[7] == "local":
                    station.append((f[2], float(f[1]) * 1e3, int(f[0]) / 1e3, 1.0))
    return spots, rbn, station


class Hour:
    def __init__(self, spots, rbn):
        from spot_policy import one_edit
        times = collections.defaultdict(set)
        for c, f, t, _ in spots:
            times[(c, round(f / 1e3))].add(round(t / 3))
        ntx = {}

        def n_tx(c, kb):
            if (c, kb) not in ntx:
                ntx[(c, kb)] = len(set().union(*[times.get((c, kb + d), set()) for d in (-1, 0, 1)]))
            return ntx[(c, kb)]
        bucket = collections.defaultdict(set)
        for c, kb in times:
            bucket[kb].add(c)
        rb = collections.defaultdict(list)
        for c, khz, t in rbn:
            rb[round(khz)].append((c, khz, t))
        self.rows, rival, keys = [], {}, {}
        for c, f, t, p in spots:
            kb = round(f / 1e3)
            k = n_tx(c, kb)
            if (c, kb) not in rival:
                near = set().union(*[bucket.get(kb + d, set()) for d in (-1, 0, 1)])
                rival[(c, kb)] = any(one_edit(r, c) and n_tx(r, kb) > k for r in near)
                keys[(c, kb)] = (c, f / 1e3, t)
            self.rows.append((c, k, rival[(c, kb)], p, (c, kb)))
        self.status = {}
        for key, (c, khz, t) in keys.items():
            near = [r for d in (-1, 0, 1) for r in rb.get(round(khz) + d, ())
                    if abs(r[1] - khz) <= 1.0 and t - 300 <= r[2] <= t + 1800]
            self.status[key] = ("conf" if any(r[0] == c for r in near) else
                                "bust" if any(one_edit(r[0], c) for r in near) else "unconf")

    def score(self, min_tx, min_tx_known, rivals, known, min_p_single=0.0):
        keys = set()
        for c, k, rw, p, key in self.rows:
            need = min_tx_known if c in known else min_tx
            if k < need or (rivals and rw) or (k == 1 and p < min_p_single):
                continue
            keys.add(key)
        return collections.Counter(self.status[k] for k in keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hours", nargs="+", required=True, help="YYYYMMDDHH (words-cw/<hour>.zip)")
    a = ap.parse_args()
    from spot_policy import known_calls
    logged = known_calls(1, 10**9)
    hours, station = [], []
    for h in a.hours:
        sp, rbn, st = load_hour(WORDS / f"{h}.zip")
        hours.append(Hour(sp, rbn))
        station.append(Hour(st, rbn))
        print(f"{h}: {len(sp)} call-shaped words, {len(rbn)} RBN CW spots, {len(st)} station CW spots", flush=True)

    def tot(hs, *p):
        t = collections.Counter()
        for h in hs:
            t.update(h.score(*p))
        return t

    def fmt(t):
        n = t["conf"] + t["bust"] + t["unconf"]
        return (f"confirmed {t['conf']:5d}, busts {t['bust']:4d}, unconfirmed {t['unconf']:5d} "
                f"(confirmed share {100 * t['conf'] / max(1, n):.0f} %)")
    print(f"\n{len(hours)} hours; e04's live words, RBN referee\n")
    print(f"station's extractor (its CW spots):            {fmt(tot(station, 1, 1, False, frozenset()))}")
    rows = [("raw (every call-shaped word)", (1, 1, False, frozenset())),
            ("current (2 tx + rivals)", (2, 2, True, frozenset())),
            ("precision (known 2 tx, else 3)", (3, 2, False, logged)),
            ("recall (known 1 tx + rivals, else 4)", (4, 1, True, logged))]
    for th in (0.5, 0.7, 0.9):
        rows.append((f"recall, a single read needs min p >= {th}", (4, 1, True, logged, th)))
    for name, p in rows:
        print(f"{name:46s} {fmt(tot(hours, *p))}")
    print("\nfrontier (min_tx, min_tx_known, rivals, known, min p single):")
    res = []
    for mt, mk, rv, kn, th in itertools.product((2, 3, 4), (1, 2), (False, True), ("none", "logged"), (0.0, 0.5, 0.8)):
        if mk > mt or (kn == "none" and mk != mt):
            continue
        t = tot(hours, mt, mk, rv, logged if kn == "logged" else frozenset(), th)
        res.append((t["conf"], t["bust"] + t["unconf"], (mt, mk, rv, kn, th)))
    res.sort(key=lambda r: (r[1], -r[0]))
    best = -1
    for c, bad, p in res:
        if c > best:
            best = c
            print(f"  confirmed {c:5d}  busts + unconfirmed {bad:5d}  {p}")


if __name__ == "__main__":
    main()
