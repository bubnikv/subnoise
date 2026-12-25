"""Partial CTC equals the brute-force sum over the fragment's spans (subnoise.partial_ctc)."""
import math

import torch
import torch.nn.functional as F

from subnoise.config import BLANK_INDEX
from subnoise.partial_ctc import partial_ctc_loss


def brute(lp, tgt, wp):
    T = lp.shape[0]
    terms = []
    for a in range(T):
        for b in range(a, T):
            n = b - a + 1
            if n < len(tgt):
                continue
            nll = F.ctc_loss(lp[a:b + 1, None], torch.tensor([tgt]), torch.tensor([n]), torch.tensor([len(tgt)]),
                             blank=BLANK_INDEX, reduction="sum", zero_infinity=False)
            if math.isfinite(nll.item()):
                terms.append(-nll + wp * (T - n))
    return -torch.logsumexp(torch.stack(terms), 0)


def test_matches_brute_force():
    torch.manual_seed(0)
    for wp in (0.0, -0.3):
        lp = torch.log_softmax(torch.randn(2, 9, 42, dtype=torch.float64), -1)
        tg = [[3, 3, 7], [5]]
        got = partial_ctc_loss(lp, tg, wp, reduction="none")
        for b in range(2):
            assert abs(got[b].item() - brute(lp[b], tg[b], wp).item()) < 1e-6


def test_gradient_flows_and_call_is_found():
    torch.manual_seed(1)
    x = torch.zeros(1, 30, 42, requires_grad=True)
    opt = torch.optim.Adam([x], lr=0.3)
    for _ in range(150):
        loss = partial_ctc_loss(torch.log_softmax(x, -1), [[10, 11, 12]], wild_penalty=-0.5)
        opt.zero_grad(); loss.backward(); opt.step()
    am = x.argmax(-1)[0].tolist()
    out = [c for i, c in enumerate(am) if c != BLANK_INDEX and (i == 0 or c != am[i - 1])]
    assert out == [10, 11, 12]


def test_fast_path_equals_the_reference():
    """The C forward-backward (analytic gradient) = the PyTorch loop (autograd), loss and gradient."""
    from subnoise.partial_ctc import _lib, partial_ctc_loss_fast
    assert _lib() is not None
    torch.manual_seed(3)
    for wp in (0.0, -0.2):
        x = torch.randn(3, 50, 42, dtype=torch.float32)
        tg = [[3, 3, 7], [5], [9, 10, 11, 12]]
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        la = partial_ctc_loss(torch.log_softmax(a.double(), -1), tg, wp, reduction="none")
        lb = partial_ctc_loss_fast(torch.log_softmax(b, -1), tg, wp, reduction="none")
        assert torch.allclose(la.float(), lb, atol=1e-4)
        (la * torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)).sum().backward()
        (lb * torch.tensor([1.0, 2.0, 0.5])).sum().backward()
        assert torch.allclose(a.grad, b.grad, atol=1e-4)


def test_fast_path_infeasible_fragment_is_zero():
    """A fragment that cannot fit in T frames: loss 0 and no gradient (as CTCLoss(zero_infinity=True))."""
    from subnoise.partial_ctc import partial_ctc_loss_fast
    x = torch.randn(2, 6, 42, requires_grad=True)
    loss = partial_ctc_loss_fast(torch.log_softmax(x, -1), [[3, 3, 3, 3], [5]], reduction="none")
    assert loss[0].item() == 0.0 and torch.isfinite(loss).all()
    loss.sum().backward()
    assert torch.isfinite(x.grad).all()
