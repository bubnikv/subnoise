"""The "short" bench group and the strict (whole-over) scoring."""
import itertools

import numpy as np

from subnoise.eval.conditions import GROUPS, conditions
from subnoise.eval.overs import render_over
from subnoise.eval.score import full_errors, lev, payload_errors


def lev_ref(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def test_lev_matches_reference():
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = "".join(rng.choice(list("AB T5"), rng.integers(0, 8)))
        b = "".join(rng.choice(list("AB T5"), rng.integers(0, 8)))
        assert lev(a, b) == lev_ref(a, b), (a, b)


def test_false_text_counts_only_strictly():
    assert payload_errors("TU", "E TU T") == 0
    assert full_errors("TU", "E  TU T ") == 4          # "E " and " T" added; spaces normalised
    assert full_errors("VVV TU", "VVV TU") == 0


def test_short_overs():
    cs = [c for c in conditions() if c.group == "short"]
    assert "short" in GROUPS and len(cs) == 9
    for c, seed in itertools.product(cs, range(3)):
        ov = render_over(c, seed)
        assert ov.ref == ov.payload and not ov.ref.startswith("VVV")
        on = np.flatnonzero(np.abs(ov.signal) > 1e-3)
        assert on[0] / 3200 > 2.5                       # ~3 s of noise before
        assert (ov.signal.size - on[-1]) / 3200 > 7.5   # 8 s after
