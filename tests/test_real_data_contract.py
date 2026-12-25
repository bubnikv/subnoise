"""Real shards carry their normalisation; the trainer refuses a model they do not match (CODEX follow-up P1)."""
import numpy as np
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.real_data import RealPool, mix_batch


def _shard(path, norm, n=4):
    shape = (n, 801, 3) if norm in ("window", "legacy") else (n, 2, 801, 3)
    kw = dict(feats=np.ones(shape, np.float16), key=np.zeros((n, 401), np.float16), has_key=np.ones(n, bool),
              targets=np.array([1, 2] * n, np.int8), offsets=np.arange(0, 2 * n + 1, 2, dtype=np.int64),
              snr=np.zeros(n, np.float32), clip_id=np.array(["c"] * n))
    if norm is not None and norm != "legacy":
        kw["norm"] = np.array(norm)
    np.savez(path, **kw)


def _batch(channels, B=6):
    return (torch.zeros(B, channels, 801, 3), torch.ones(2 * B, dtype=torch.long), torch.full((B,), 2),
            torch.zeros(B), torch.zeros(B, 401), torch.zeros(B, 401))


def test_window_shards(tmp_path):
    _shard(tmp_path / "a.npz", "legacy")                  # shards written before the field: window
    pool = RealPool(tmp_path)
    assert pool.norm == "window" and pool.channels == 1
    pool.check(ModelConfig())
    with pytest.raises(ValueError):
        pool.check(ModelConfig(in_channels=2, input_norm="running"))
    with pytest.raises(ValueError):                       # no silent broadcast into a 2-channel batch
        mix_batch(_batch(2), pool, 2, False)
    out = mix_batch(_batch(1), pool, 2, False)
    assert out[0].shape == (6, 1, 801, 3)


def test_running_shards(tmp_path):
    _shard(tmp_path / "a.npz", "running")
    pool = RealPool(tmp_path)
    pool.check(ModelConfig(in_channels=2, input_norm="running"))
    with pytest.raises(ValueError):
        pool.check(ModelConfig())
    out = mix_batch(_batch(2), pool, 3, False)
    assert out[0][3:].mean() == 1.0 and out[0].shape == (6, 2, 801, 3)


def test_mixed_shards_refused(tmp_path):
    _shard(tmp_path / "a.npz", "window")
    _shard(tmp_path / "b.npz", "running")
    with pytest.raises(ValueError):
        RealPool(tmp_path)


def test_key_targets_on_the_simulator_grid():
    """Frame t covers t x 30 ms +- 15 ms (csim render_scene); frames holding a mark edge are masked."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from prep_real_clips import key_share
    k, m = key_share([(0, 60_000)], 0.0)                  # key down 0 .. 60 ms
    assert np.allclose(k[:4], [0.5, 1.0, 0.5, 0.0], atol=1e-5)
    assert list(m[:4]) == [0.0, 1.0, 0.0, 1.0]
    k, m = key_share([(1_000_000, 1_090_000)], 2.0)       # 3.00 .. 3.09 s: frames 100 .. 103
    assert np.allclose(k[99:105], [0.0, 0.5, 1.0, 1.0, 0.5, 0.0], atol=1e-4)


def test_per_frame_key_mask_reaches_the_batch(tmp_path):
    n = 4
    km = np.ones((n, 401), np.float16)
    km[:, 10] = 0
    np.savez(tmp_path / "a.npz", feats=np.ones((n, 801, 3), np.float16), key=np.zeros((n, 401), np.float16),
             key_mask=km, has_key=np.ones(n, bool), targets=np.array([1, 2] * n, np.int8),
             offsets=np.arange(0, 2 * n + 1, 2, dtype=np.int64), snr=np.zeros(n, np.float32),
             clip_id=np.array(["c"] * n), norm=np.array("window"))
    out = mix_batch(_batch(1), RealPool(tmp_path), 2, True)
    mask = out[-1]
    assert mask[:4].min() == 1 and mask[4:, 10].max() == 0 and mask[4:, 11].min() == 1
