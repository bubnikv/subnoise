"""RBN-consensus cleaning of the off-contest referee (runs/skimmer/rbnclean_preregistered.txt). The referee outside the
telnet feeds' days is the raw RBN archive (scripts/ok1hra_spots.slice_references: European spotters = the recall
truth, all spotters = confirmation); it carries RBN's own busts (RN3QOT, DL3ATETT). A referee spot of call c at f kHz,
time t is kept when
  - no bust: no call c' one edit from c has >= 2 distinct spotters and >= 2x c's spotters within +-0.5 kHz of f
    and +-600 s of t (c is then a bust of c'), and
  - confirmed: c has >= K distinct spotters (any continent) within +-0.5 kHz and +-600 s, or c is in the Club Log
    SCP (a known call heard by one skimmer is kept).
spot_policy.load_slice applies it when spot_policy.CLEAN = K > 0 (scorers' --clean K).
"""
from __future__ import annotations

import collections
import functools
import gzip
from pathlib import Path

DICTS = Path("/mnt/data/subnoise/dicts")
WIN_S, WIN_KHZ = 600.0, 0.5


@functools.lru_cache(maxsize=1)
def clublog() -> frozenset:
    with gzip.open(DICTS / "clublog_scp/clublog.scp.gz", "rt", errors="replace") as f:
        return frozenset(l.strip().upper() for l in f if l.strip() and l[0] not in "#!")


def clean(spots: list, pool: list, k: int) -> tuple[list, collections.Counter]:
    """spots: referee dicts (call, khz, t, spotter) to judge; pool: every RBN spot around them (the band, +-WIN_S
    beyond) -> (kept spots, reasons counter)."""
    from spot_policy import one_edit
    by_call = collections.defaultdict(list)
    for r in pool:
        by_call[r["call"]].append(r)

    @functools.lru_cache(maxsize=None)
    def spotters(c, khz, t):
        return len({r["spotter"] for r in by_call.get(c, ()) if abs(r["khz"] - khz) <= WIN_KHZ and abs(r["t"] - t) <= WIN_S})

    near = [(r["call"], r["khz"], r["t"]) for r in pool]
    kept, why = [], collections.Counter()
    known = clublog()
    for s in spots:
        c, f, t = s["call"], s["khz"], s["t"]
        n = spotters(c, round(f, 1), round(t))
        rivals = {c2 for c2, f2, t2 in near if c2 != c and abs(f2 - f) <= WIN_KHZ and abs(t2 - t) <= WIN_S
                  and one_edit(c, c2)}
        if any((m := spotters(c2, round(f, 1), round(t))) >= 2 and m >= 2 * n for c2 in rivals):
            why["bust"] += 1
            continue
        if n < k and c not in known:
            why["unconfirmed"] += 1
            continue
        why["kept"] += 1
        kept.append(s)
    return kept, why


def clean_refs(refs: dict, mt: dict, T0: float, T1: float, k: int, pad: float = 300.0) -> dict:
    """slice_references' dict -> the same with skim and rbn cleaned (rbn-archive slices only; feeds: unchanged)."""
    if refs["kind"] != "rbn-archive" or k <= 0:
        return refs
    from ok1hra_spots import rbn_archive
    lo, hi = (mt["center"] - 0.45 * mt["rate"]) / 1e3, (mt["center"] + 0.45 * mt["rate"]) / 1e3
    pool = rbn_archive(T0 - pad - WIN_S, T1 + pad + WIN_S, lo - 1, hi + 1)
    rbn, why = clean(refs["rbn"], pool, k)
    keep = {id(r) for r in rbn}
    out = dict(refs)
    out["rbn"] = rbn
    out["skim"] = [r for r in refs["skim"] if id(r) in keep]
    out["clean"] = why
    return out
