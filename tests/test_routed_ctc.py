"""Per-row routing between full-transcription CTC and call-only partial CTC (subnoise.partial_ctc.routed_ctc_loss)."""
import numpy as np
import torch

from subnoise.config import BLANK_INDEX, CHARS
from subnoise.contains_ctc import contains_ctc_loss
from subnoise.partial_ctc import CALL, FULL, partial_ctc_loss, routed_ctc_loss
from subnoise.real_data import RealPool, mix_batch

CTC = torch.nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
IDX = {c: i for i, c in enumerate(CHARS)}


def _t(s):
    return [IDX[c] for c in s]


def test_all_full_rows_equal_plain_ctc():
    torch.manual_seed(0)
    lp = torch.log_softmax(torch.randn(60, 3, 42), -1)
    tg = [_t("CQ"), _t("OK1"), _t("5NN")]
    targets, tlen = torch.tensor(sum(tg, [])), torch.tensor([len(x) for x in tg])
    ref = CTC(lp, targets, torch.full((3,), 60), tlen)
    got, _, _ = routed_ctc_loss(lp, targets, tlen, torch.tensor([FULL] * 3), CTC)
    got2, _, _ = routed_ctc_loss(lp, targets, tlen, None, CTC)
    assert torch.allclose(got, ref) and torch.allclose(got2, ref)


def test_mixed_rows_weighting():
    torch.manual_seed(1)
    lp = torch.log_softmax(torch.randn(80, 2, 42), -1)
    tg = [_t("CQ TEST"), _t("OK1ABC")]
    targets, tlen = torch.tensor(sum(tg, [])), torch.tensor([len(x) for x in tg])
    l_full = CTC(lp[:, :1], torch.tensor(tg[0]), torch.tensor([80]), torch.tensor([len(tg[0])]))
    for call_loss, f in (("contains", lambda x: contains_ctc_loss(x.double(), [tg[1]], reduction="none")[0].float()),
                         ("partial", lambda x: partial_ctc_loss(x, [tg[1]], reduction="none")[0])):
        got, lf, lc = routed_ctc_loss(lp, targets, tlen, torch.tensor([FULL, CALL]), CTC, call_weight=2.0,
                                      call_loss=call_loss)
        l_call = f(lp[:, 1:].transpose(0, 1)) / 6
        assert torch.allclose(got, (l_full + 2.0 * l_call) / 2, atol=1e-4), call_loss


def test_call_row_does_not_suppress_other_text():
    """A window holding 'CQ' (frames 10-20) and the call (frames 100-130): plain CTC with the call as the whole
    target pushes the CQ frames towards blank; the call loss (contains-CTC, the default) leaves them almost
    untouched; the first partial CTC graph (edge blanks) also pushes them towards blank."""
    T = 200
    logits = torch.full((T, 1, 42), -4.0)
    logits[:, 0, BLANK_INDEX] = 2.0
    for k, c in enumerate("CQ"):
        logits[10 + 5 * k, 0, :] = -4.0
        logits[10 + 5 * k, 0, IDX[c]] = 4.0
    for k, c in enumerate("OK1ABC"):
        logits[100 + 5 * k, 0, :] = -4.0
        logits[100 + 5 * k, 0, IDX[c]] = 4.0
    tgt = torch.tensor(_t("OK1ABC"))

    def grad(kind, **kw):
        x = logits.clone().requires_grad_(True)
        loss, _, _ = routed_ctc_loss(torch.log_softmax(x, -1), tgt, torch.tensor([6]), torch.tensor([kind]), CTC,
                                     **kw)
        loss.backward()
        return x.grad[8:22].abs().sum().item()
    assert grad(CALL) < 0.05 * grad(FULL)
    assert grad(CALL, call_loss="partial") < 0.05 * grad(FULL)
    assert grad(CALL, call_loss="partial", edge_blanks=True) > 10 * grad(CALL)


def _shard(path, n, kind):
    tg = _t("OK1ABC")
    np.savez(path, feats=np.full((n, 801, 3), 2 + kind, np.float16), key=np.zeros((n, 401), np.float16),
             has_key=np.ones(n, bool), targets=np.array(tg * n, np.int8),
             offsets=np.arange(0, len(tg) * n + 1, len(tg), dtype=np.int64), snr=np.zeros(n, np.float32),
             clip_id=np.array(["c"] * n), norm=np.array("window"), kind=np.full(n, kind, np.int8))


def test_two_pools_fill_their_rows(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "c").mkdir()
    _shard(tmp_path / "r" / "a.npz", 4, 0)
    _shard(tmp_path / "c" / "a.npz", 4, 1)
    B = 8
    batch = (torch.zeros(B, 1, 801, 3), torch.tensor(_t("CQ") * B), torch.full((B,), 2), torch.zeros(B),
             torch.zeros(B, 401), torch.zeros(B, 401))
    *b, km, kinds = mix_batch(batch, RealPool(tmp_path / "r"), 2, True)
    *b, km, kinds = mix_batch(tuple(b), RealPool(tmp_path / "c"), 3, True, key_mask=km, kinds=kinds, end=B - 2)
    assert kinds.tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    assert b[0][3:6].mean() == 3 and b[0][6:].mean() == 2 and b[0][:3].abs().sum() == 0
    assert b[2].tolist() == [2, 2, 2, 6, 6, 6, 6, 6]
    assert km[3:6].max() == 0 and km[6:].min() == 1 and km[:3].min() == 1


def test_unlabeled_rows_have_no_ctc_term():
    from subnoise.partial_ctc import UNLABELED
    torch.manual_seed(2)
    lp = torch.log_softmax(torch.randn(80, 3, 42), -1)
    tg = [_t("CQ TEST"), [], _t("OK1ABC")]
    targets, tlen = torch.tensor(sum(tg, [])), torch.tensor([len(x) for x in tg])
    got, _, _ = routed_ctc_loss(lp, targets, tlen, torch.tensor([FULL, UNLABELED, FULL]), CTC)
    ref = CTC(lp[:, [0, 2]], torch.tensor(tg[0] + tg[2]), torch.tensor([80, 80]), torch.tensor([7, 6]))
    assert torch.allclose(got, ref, atol=1e-5)


def test_unlabeled_pool_kind(tmp_path):
    from subnoise.partial_ctc import UNLABELED
    (tmp_path / "u").mkdir()
    _shard(tmp_path / "u" / "a.npz", 4, 1)
    pool = RealPool(tmp_path / "u", as_kind=UNLABELED)
    assert (pool.kind == UNLABELED).all()
    B = 6
    batch = (torch.zeros(B, 1, 801, 3), torch.tensor(_t("CQ") * B), torch.full((B,), 2), torch.zeros(B),
             torch.zeros(B, 401), torch.zeros(B, 401))
    *b, km, kinds = mix_batch(batch, pool, 2, True)
    assert kinds.tolist() == [0, 0, 0, 0, 2, 2] and km[4:].abs().sum() == 0
