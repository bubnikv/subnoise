"""Bench groups added 2026-12-25 (farnsworth, qrn, pileup): appended, outside the default groups."""
import numpy as np

from subnoise.eval.conditions import ALL_GROUPS_EXTRA, GROUPS, conditions
from subnoise.eval.overs import envelope


def test_new_groups_are_extra_and_appended():
    groups = [c.group for c in conditions()]
    for g in ("farnsworth", "qrn", "pileup"):
        assert g in ALL_GROUPS_EXTRA and g not in GROUPS
        assert groups.index(g) > groups.index("diversity")


def _gaps(env):
    on = env > 0.5
    edges = np.flatnonzero(np.diff(on.astype(int)))
    runs = np.diff(edges)
    return runs[1::2] if on[edges[0] + 1] else runs[::2]           # key-up runs between marks


def test_farnsworth_stretches_gaps_whole_and_every_other_word():
    rng = lambda: np.random.default_rng(0)                         # noqa: E731
    base = _gaps(envelope("AB CD EF", 18, 0.0, 0.1, 0.0, rng()))
    fw = _gaps(envelope("AB CD EF", 18, 0.0, 0.1, 0.0, rng(), farnsworth_wpm=8.0))
    assert fw.max() > 2 * base.max() and fw.sum() > base.sum()
    alt = _gaps(envelope("AB CD EF", 18, 0.0, 0.1, 0.0, rng(), farnsworth_wpm=8.0, fw_alternate=True))
    assert base.sum() < alt.sum() < fw.sum()
