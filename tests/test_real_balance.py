"""RealPool's recording balance (train.py --real-balance)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from subnoise.real_data import RealPool  # noqa: E402


def _shards(d: Path, sizes: dict):
    """One shard per recording: sizes {recording: windows}; clip ids r<rec>-<i>."""
    rng = np.random.default_rng(0)
    rows = []
    for rec, n in sizes.items():
        ids = np.array([f"r{rec}-{i}" for i in range(n)])
        np.savez(d / f"{rec}.npz", feats=rng.standard_normal((n, 801, 3)).astype(np.float16),
                 key=np.zeros((n, 401), np.float16), has_key=np.zeros(n, bool),
                 targets=np.ones(n, np.int8), offsets=np.arange(n + 1), clip_id=ids)
        rows += [f"{i}\t{rec}" for i in ids]
    (d / "clip_recording.tsv").write_text("\n".join(rows) + "\n")


def test_balance_zero_samples_as_before(tmp_path):
    _shards(tmp_path, {"a": 50, "b": 5})
    p0 = RealPool(tmp_path, seed=3)
    p1 = RealPool(tmp_path, seed=3, balance=0.0)
    assert p1.p is None
    p0.sample(64), p1.sample(64)
    assert np.array_equal(p0.last_idx, p1.last_idx)
    assert np.array_equal(p0.last_idx, np.random.default_rng(3).integers(55, size=64))


def test_balance_one_draws_recordings_equally(tmp_path):
    _shards(tmp_path, {"a": 900, "b": 90, "c": 10})
    pool = RealPool(tmp_path, seed=1, balance=1.0)
    assert pool.n_recordings == 3 and abs(pool.eff_recordings - 3.0) < 1e-6
    pool.sample(30000)
    first = np.array([0, 900, 990])                     # shards load sorted: a, b, c
    rec = np.searchsorted(first, pool.last_idx, side="right") - 1
    share = np.bincount(rec, minlength=3) / len(rec)
    assert np.allclose(share, 1 / 3, atol=0.02)
    half = RealPool(tmp_path, seed=1, balance=0.5)       # square root: 30 : 9.5 : 3.2
    w = np.array([900, 90, 10]) ** 0.5
    assert np.allclose(np.bincount(np.searchsorted(first, np.arange(1000), side="right") - 1,
                                   weights=half.p), w / w.sum())


def test_balance_needs_the_table(tmp_path):
    _shards(tmp_path, {"a": 5})
    (tmp_path / "clip_recording.tsv").unlink()
    with pytest.raises(FileNotFoundError):
        RealPool(tmp_path, balance=0.5)
