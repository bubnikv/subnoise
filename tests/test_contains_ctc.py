"""Contains-CTC = brute-force sum over CTC paths whose collapsed string contains the fragment; normalised."""
import itertools
import math

import torch

from subnoise.config import BLANK_INDEX
from subnoise.contains_ctc import contains_ctc_loss, kmp_delta

CLS = [3, 4, 5, BLANK_INDEX]          # the classes carrying probability in the brute-force cases


def _collapse(path):
    out, prev = [], None
    for c in path:
        if c != BLANK_INDEX and c != prev:
            out.append(c)
        prev = c
    return out


def _contains(s, f):
    return any(s[i:i + len(f)] == f for i in range(len(s) - len(f) + 1))


def _logits(T, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.full((T, 42), -1e4, dtype=torch.float64)
    x[:, CLS] = torch.randn(T, len(CLS), generator=g, dtype=torch.float64)
    return torch.log_softmax(x, -1)


def test_kmp_delta():
    d = kmp_delta([3, 3, 4], 42)
    assert d[0, 3] == 1 and d[1, 3] == 2 and d[2, 3] == 2 and d[2, 4] == 3 and d[1, 4] == 0 and d[3, 5] == 3


def test_matches_brute_force():
    for seed, frag in enumerate(([3, 4], [3, 3], [4, 3, 4], [5], [3, 4, 3, 5])):
        T = 7
        lp = _logits(T, seed)
        p = lp.exp()
        tot = 0.0
        for path in itertools.product(CLS, repeat=T):
            if _contains(_collapse(path), frag):
                tot += math.prod(p[t, c].item() for t, c in enumerate(path))
        got = contains_ctc_loss(lp[None], [frag], reduction="none")[0].item()
        assert abs(got - (-math.log(tot))) < 1e-9, (frag, got, -math.log(tot))


def test_batch_of_different_lengths_equals_single_items():
    lp = torch.stack([_logits(9, 11), _logits(9, 12)])
    frags = [[3, 4, 5], [4]]
    both = contains_ctc_loss(lp, frags, reduction="none")
    for b in range(2):
        assert torch.allclose(both[b], contains_ctc_loss(lp[b:b + 1], [frags[b]], reduction="none")[0])


def test_normalised_no_reward_for_copies_or_blanks():
    """From uniform posteriors: training raises P(contains) to ~1 with one copy; the loss never goes below 0."""
    torch.manual_seed(1)
    x = torch.zeros(1, 30, 42, requires_grad=True)
    opt = torch.optim.Adam([x], lr=0.3)
    for _ in range(150):
        loss = contains_ctc_loss(torch.log_softmax(x, -1), [[10, 11, 12]])
        opt.zero_grad(); loss.backward(); opt.step()
        assert loss.item() >= -1e-9
    assert loss.item() < 0.05
    am = x.argmax(-1)[0].tolist()
    assert _contains(_collapse(am), [10, 11, 12])


def test_fast_path_equals_the_reference():
    """The C forward-backward (analytic gradient) = the PyTorch version (autograd), loss and gradient."""
    from subnoise.contains_ctc import _lib, contains_ctc_loss_fast
    assert _lib() is not None
    torch.manual_seed(3)
    x = torch.randn(4, 120, 42, dtype=torch.float32) * 3
    tg = [[3, 3, 7], [5], [9, 10, 9, 10, 11], [20, 21]]
    a = x.clone().requires_grad_(True)
    b = x.clone().requires_grad_(True)
    la = contains_ctc_loss(torch.log_softmax(a.double(), -1), tg, reduction="none")
    lb = contains_ctc_loss_fast(torch.log_softmax(b, -1), tg, reduction="none")
    assert torch.allclose(la.float(), lb, atol=1e-4, rtol=1e-5), (la, lb)
    w = torch.tensor([1.0, 2.0, 0.5, 1.5])
    (la * w.double()).sum().backward()
    (lb * w).sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-4)


def test_fast_path_long_window_no_underflow():
    from subnoise.contains_ctc import contains_ctc_loss_fast
    torch.manual_seed(4)
    lp = torch.log_softmax(torch.randn(2, 401, 42) * 4, -1)
    loss = contains_ctc_loss_fast(lp, [[3, 4, 5, 6, 7, 8], [10]], reduction="none")
    ref = contains_ctc_loss(lp.double(), [[3, 4, 5, 6, 7, 8], [10]], reduction="none")
    assert torch.isfinite(loss).all() and torch.allclose(loss.double(), ref, rtol=1e-4)
