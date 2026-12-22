"""CTC decoding helpers and metrics."""
from __future__ import annotations

import numpy as np

from .config import BLANK_INDEX, CHARS


def greedy_decode(log_probs: np.ndarray) -> str:
    """log_probs [T, C] -> text (collapse repeats, drop blanks, squeeze spaces)."""
    idx = log_probs.argmax(-1)
    out, prev = [], -1
    for i in idx:
        if i != prev and i != BLANK_INDEX:
            out.append(CHARS[i])
        prev = i
    return " ".join("".join(out).split())


def edit_distance(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def cer(hyp: str, ref: str) -> float:
    return edit_distance(hyp, ref) / max(len(ref), 1)
