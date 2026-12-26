"""Distillation losses (subnoise.kd), precomputed posteriors (scripts/kd_posteriors.py) and RealPool sidecars."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from subnoise.kd import dense_kd_rows, sparse_kd_rows, topk_posteriors  # noqa: E402


def _lp(*shape, seed=0, sharp=1.0):
    g = torch.Generator().manual_seed(seed)
    return F.log_softmax(sharp * torch.randn(*shape, generator=g), dim=-1)


def test_dense_equals_earlier_inline_loss():
    s, t, tau = _lp(50, 4, 42, seed=1), _lp(50, 4, 42, seed=2), 2.0
    s_log = F.log_softmax(s / tau, dim=-1)
    tp = F.softmax(t / tau, dim=-1)
    old = (tp * (torch.log(tp.clamp(min=1e-8)) - s_log)).sum(-1).mean()
    assert torch.allclose(dense_kd_rows(s, t, tau).mean(), old, atol=1e-6)


def test_sparse_with_all_classes_equals_dense():
    s, t, tau = _lp(30, 3, 42, seed=3), _lp(30, 3, 42, seed=4), 2.0
    idx, v = topk_posteriors(t.transpose(0, 1), 42)
    got = sparse_kd_rows(s, idx.long(), v.float(), tau)
    assert torch.allclose(got, dense_kd_rows(s, t, tau), atol=2e-3)          # float16 storage


def test_sparse_top8_close_on_peaked_posteriors():
    g = torch.Generator().manual_seed(6)                       # CTC-like: one class dominates each frame
    logits = torch.randn(30, 3, 42, generator=g)
    logits.scatter_add_(-1, torch.randint(0, 42, (30, 3, 1), generator=g), torch.full((30, 3, 1), 9.0))
    s, t, tau = _lp(30, 3, 42, seed=5), F.log_softmax(logits, -1), 2.0
    idx, v = topk_posteriors(t.transpose(0, 1), 8)
    got = sparse_kd_rows(s, idx.long(), v.float(), tau)
    ref = dense_kd_rows(s, t, tau)
    assert ((got - ref).abs() / ref).max() < 0.1


def test_sparse_zero_when_student_is_teacher_and_has_gradient():
    t = _lp(20, 2, 42, seed=7, sharp=8.0)
    idx, v = topk_posteriors(t.transpose(0, 1), 42)
    assert sparse_kd_rows(t, idx.long(), v.float(), 1.0).abs().max() < 1e-2
    s = _lp(20, 2, 42, seed=8).requires_grad_()
    sparse_kd_rows(s, idx.long(), v.float(), 2.0).sum().backward()
    assert s.grad.abs().sum() > 0


def test_precompute_and_pool(tmp_path):
    """kd_posteriors.py on a tiny untrained teacher; RealPool loads the sidecars and maps them to sample()."""
    from subnoise.config import ModelConfig
    from subnoise.model import NarrowConformer
    from subnoise.real_data import RealPool, sampled_posteriors
    cfg = ModelConfig(d_model=32, ff_dim=64, n_layers=1, input_norm="running", frontend_norm="batch",
                      in_channels=2)
    m = NarrowConformer(cfg)
    ck = tmp_path / "t" / "best.pt"
    ck.parent.mkdir()
    torch.save({"model": m.state_dict(), "cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}}, ck)
    data = tmp_path / "pool"
    data.mkdir()
    rng = np.random.default_rng(0)
    for name, n in (("a", 3), ("b", 2)):
        np.savez(data / f"{name}.npz", feats=rng.standard_normal((n, 2, 801, 3)).astype(np.float16),
                 key=np.zeros((n, 401), np.float16), key_mask=np.zeros((n, 401), np.float16),
                 has_key=np.zeros(n, bool), targets=np.zeros(0, np.int8), offsets=np.zeros(n + 1, np.int64),
                 norm=np.array("running"), kind=np.full(n, 2, np.int8))
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "kd_posteriors.py"), "--teacher", str(ck),
                        "--data", str(data), "--topk", "4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in (data / "post-t").glob("*.npz")) == ["a.npz", "b.npz"]
    np.savez(data / "c.npz", **dict(np.load(data / "b.npz")))           # a new shard without posteriors
    pool = RealPool(data, seed=1, as_kind=2, posteriors="t")
    assert pool.skipped == 1 and len(pool) == 5 and pool.post_idx.shape == (5, 401, 4)
    f, *_ = pool.sample(4)
    idx, lp = sampled_posteriors(pool)
    with torch.no_grad():
        want = m.eval()(f)
    wi, wv = topk_posteriors(want, 4)
    assert torch.equal(idx, wi.long()) or (idx != wi.long()).float().mean() < 0.01   # ties under float16
    assert torch.allclose(lp, wv.float(), atol=1e-2)


def test_pseudo_targets():
    from subnoise.config import BLANK_INDEX as B, CHARS
    from subnoise.kd import pseudo_targets
    sp, a, c = CHARS.index(" "), CHARS.index("A"), CHARS.index("C")
    top1 = torch.tensor([[B, a, a, B, a, sp, sp, B, c, B, sp],       # "AA C" (repeat split by a blank)
                         [B, B, B, B, B, B, B, B, B, B, B],           # nothing
                         [sp, c, c, B, B, B, B, B, B, B, B]])         # "C", unsure
    lp1 = torch.log(torch.tensor([[0.9] * 11, [0.99] * 11, [0.5] * 11]))
    seqs, keep = pseudo_targets(top1, lp1, B, sp, 0.8)
    assert seqs[0] == [a, a, sp, c] and seqs[1] == [] and seqs[2] == [c]
    assert keep.tolist() == [True, False, False]
