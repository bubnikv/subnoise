"""Partial CTC equals the brute-force sum over the fragment's spans (subnoise.partial_ctc)."""
import math

import torch
import torch.nn.functional as F

from subnoise.config import BLANK_INDEX
from subnoise.partial_ctc import partial_ctc_loss


def _p(lp, tgt, a, b):
    """P_ctc(tgt | frames a..b) (0 for an empty or too short range)."""
    n = b - a + 1
    if n < 1:
        return 0.0
    nll = F.ctc_loss(lp[a:b + 1, None], torch.tensor([tgt]), torch.tensor([n]), torch.tensor([len(tgt)]),
                     blank=BLANK_INDEX, reduction="sum", zero_infinity=False)
    return math.exp(-nll.item()) if math.isfinite(nll.item()) else 0.0


def brute(lp, tgt, wp, edge_blanks=False):
    """-log sum over spans a..b; without edge blanks only the alignments whose first and last frames are characters:
    P(a..b) - Pb(a) P(a+1..b) - Pb(b) P(a..b-1) + Pb(a) Pb(b) P(a+1..b-1) (inclusion-exclusion on edge blanks)."""
    T = lp.shape[0]
    pb = lp[:, BLANK_INDEX].exp().tolist()
    tot = 0.0
    for a in range(T):
        for b in range(a, T):
            v = _p(lp, tgt, a, b)
            if not edge_blanks:
                v -= pb[a] * _p(lp, tgt, a + 1, b) + pb[b] * _p(lp, tgt, a, b - 1)
                if b - 1 >= a + 1:
                    v += pb[a] * pb[b] * _p(lp, tgt, a + 1, b - 1)
                elif a != b:                         # a, b adjacent: both blank leaves nothing for the fragment
                    pass
            tot += v * math.exp(wp * (T - (b - a + 1)))
    return -math.log(tot)


def test_matches_brute_force():
    torch.manual_seed(0)
    for edge in (False, True):
        for wp in (0.0, -0.3):
            lp = torch.log_softmax(torch.randn(3, 9, 42, dtype=torch.float64), -1)
            tg = [[3, 3, 7], [5], [5, 6]]
            got = partial_ctc_loss(lp, tg, wp, reduction="none", edge_blanks=edge)
            for b in range(3):
                assert abs(got[b].item() - brute(lp[b], tg[b], wp, edge)) < 1e-6, (edge, wp, b)


def test_no_reward_for_blanks_outside_the_fragment():
    """The default graph's loss does not depend on the frames outside a confident fragment; the first graph's falls
    as those frames turn blank (what taught q7_m1a_calls to delete the words around a call)."""
    def frames(p_blank_outside):
        lp = torch.full((1, 40, 42), -12.0, dtype=torch.float64)
        lp[0, :, BLANK_INDEX] = math.log(p_blank_outside)
        lp[0, :, 20] = math.log(1 - p_blank_outside)            # some other character outside
        for t, c in ((18, 5), (19, BLANK_INDEX), (20, 6)):       # the fragment [5, 6], confident
            lp[0, t] = -12.0
            lp[0, t, c] = 0.0
        return torch.log_softmax(lp, -1)
    for edge, changes in ((False, False), (True, True)):
        lo = partial_ctc_loss(frames(0.1), [[5, 6]], edge_blanks=edge).item()
        hi = partial_ctc_loss(frames(0.99), [[5, 6]], edge_blanks=edge).item()
        assert (abs(hi - lo) > 0.5) == changes, (edge, lo, hi)


def test_gradient_flows_and_call_is_found():
    torch.manual_seed(1)
    x = torch.zeros(1, 30, 42, requires_grad=True)
    opt = torch.optim.Adam([x], lr=0.3)
    for _ in range(150):
        loss = partial_ctc_loss(torch.log_softmax(x, -1), [[10, 11, 12]], wild_penalty=-0.5, edge_blanks=True)
        opt.zero_grad(); loss.backward(); opt.step()
    am = x.argmax(-1)[0].tolist()
    out = [c for i, c in enumerate(am) if c != BLANK_INDEX and (i == 0 or c != am[i - 1])]
    assert out == [10, 11, 12]


def test_fast_path_equals_the_reference():
    """The C forward-backward (analytic gradient) = the PyTorch loop (autograd), loss and gradient."""
    from subnoise.partial_ctc import _lib, partial_ctc_loss_fast
    assert _lib() is not None
    torch.manual_seed(3)
    for edge, wp in ((False, 0.0), (False, -0.2), (True, 0.0), (True, -0.2)):
        x = torch.randn(3, 50, 42, dtype=torch.float32)
        tg = [[3, 3, 7], [5], [9, 10, 11, 12]]
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        la = partial_ctc_loss(torch.log_softmax(a.double(), -1), tg, wp, reduction="none", edge_blanks=edge)
        lb = partial_ctc_loss_fast(torch.log_softmax(b, -1), tg, wp, reduction="none", edge_blanks=edge)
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
