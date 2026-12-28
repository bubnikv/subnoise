"""Teacher-output cache (subnoise/kd_cache.py): round trip, chunking, prefetch, data-argument check; the C++
stream's per-index curriculum (the same batches whatever the prefetch timing)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from subnoise import kd_cache
from subnoise.kd_cache import DATA_ARGS, CacheReader, CacheWriter


def _args(**kw):
    a = SimpleNamespace(**{k: None for k in DATA_ARGS})
    a.seed, a.batch = 1, 4
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(kd_cache, "CHUNK", 3)
    w = CacheWriter(str(tmp_path), _args(), "teacher.pt", k=2)
    rng = np.random.default_rng(0)
    ref = []
    for step in range(7):
        lp = torch.from_numpy(rng.standard_normal((4, 5, 6)).astype(np.float32))
        key = torch.from_numpy(rng.standard_normal((4, 5)).astype(np.float32))
        sums = rng.standard_normal(4)
        w.add(step, lp, key, sums)
        ref.append((lp, key, sums))
    w.flush()
    r = CacheReader(str(tmp_path), _args())
    for step in range(7):
        idx, lpk, key, sums = r.get(step)
        lp, k0, s0 = ref[step]
        top = torch.log_softmax(lp, -1).topk(2, -1)
        assert torch.equal(idx, top.indices)
        assert torch.allclose(lpk.float(), top.values, atol=1e-2)
        assert torch.allclose(key.float(), k0, atol=1e-2)
        assert np.array_equal(sums, s0)
    with pytest.raises(SystemExit):
        r.get(9)
    with pytest.raises(SystemExit):
        CacheReader(str(tmp_path), _args(seed=2))


def test_stream_curriculum_deterministic():
    sim_cpp = pytest.importorskip("subnoise.sim_cpp")
    if not sim_cpp.available():
        pytest.skip("csim not built")

    def batches(depth, threads):
        s = sim_cpp.CppStream(seed=3, batch=2, threads=threads, depth=depth, duration_s=4.0, feat_norm="running",
                              curriculum_steps=4)
        it = iter(s)
        out = [next(it)[0].clone() for _ in range(6)]
        s.close() if hasattr(s, "close") else None
        return out

    a, b = batches(1, 1), batches(8, 3)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
