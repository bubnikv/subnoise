"""cw_bench's scoring: payload CER with a free alignment, and SNR500 crossings."""
from __future__ import annotations

import numpy as np


def normalise(text: str) -> str:
    """Single spaces, no leading or trailing space."""
    return " ".join(text.split())


def lev_free(pattern: str, text: str) -> int:
    """Levenshtein distance of `pattern` against its best-matching substring of `text` (free start and
    free end in `text`), as cw_bench's lev(pay, hyp, true). Rows vectorised: within a row,
    n[j] = min(t[j], n[j-1] + 1) is a running minimum of t[j] - j, plus j."""
    if not pattern:
        return 0
    b = np.frombuffer(text.encode("latin-1"), np.uint8)
    m = b.size
    d = np.zeros(m + 1, np.int64)                 # free start: row 0 all zeros
    j = np.arange(m + 1)
    for i, ca in enumerate(pattern.encode("latin-1"), 1):
        t = np.empty(m + 1, np.int64)
        t[0] = i
        t[1:] = np.minimum(d[1:] + 1, d[:-1] + (b != ca))
        d = np.minimum.accumulate(t - j) + j
    return int(d.min())                           # free end


def lev(a: str, b: str) -> int:
    """Plain Levenshtein distance (no free ends): text the decoder adds before or after counts."""
    if not a:
        return len(b)
    bb = np.frombuffer(b.encode("latin-1"), np.uint8)
    j = np.arange(bb.size + 1)
    d = j.astype(np.int64)
    for i, ca in enumerate(a.encode("latin-1"), 1):
        t = np.empty(bb.size + 1, np.int64)
        t[0] = i
        t[1:] = np.minimum(d[1:] + 1, d[:-1] + (bb != ca))
        d = np.minimum.accumulate(t - j) + j
    return int(d[-1])


def full_errors(ref: str, hyp: str) -> int:
    """Strict errors: lev(ref, hyp) over the whole over, so false text in the silence around it counts."""
    return lev(ref, normalise(hyp))


def payload_errors(payload: str, hyp: str) -> int:
    """cw_bench's pay_dist: min(lev_free(payload, hyp), len(payload))."""
    return min(lev_free(payload, normalise(hyp)), len(payload))


def crossing(points: list[tuple[float, float]], level: float) -> float:
    """First SNR (ascending) where CER falls to <= level, interpolated (bench.py's crossing)."""
    pts = sorted(points)
    if pts and pts[0][1] <= level:
        return pts[0][0]
    for (s0, c0), (s1, c1) in zip(pts, pts[1:]):
        if c0 > level >= c1:
            return s0 + (c0 - level) / (c0 - c1) * (s1 - s0)
    return float("nan")
