"""NarrowConformer.use_flex (FlexAttention: band as a block mask, relative bias in the kernel) = the SDPA path."""
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.model import NarrowConformer

ST = dict(in_channels=2, input_norm="running", frontend_norm="batch", pos_enc="rel", attn_left=20, attn_right=5,
          aux_heads=True, dropout=0.0)


def _pair(**kw):
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig(**{**ST, **kw}))
    with torch.no_grad():
        for b in m.modules():
            if hasattr(b, "rel_bias"):
                b.rel_bias.normal_(0, 0.5)
    return m


@pytest.mark.parametrize("kw", [dict(), dict(d_model=96, ff_dim=192), dict(n_layers=4, layer_rates="1,2,2,1"),
                                dict(attn_left=0, attn_right=0)])
def test_flex_equals_sdpa(kw):
    m = _pair(**kw).train()
    torch.manual_seed(1)
    x = torch.randn(3, 2, 301, 3)
    lengths = torch.tensor([301, 250, 177])
    outs, grads = [], []
    for flex in (False, True):
        m.use_flex = flex
        m.zero_grad()
        lp, key, _ = m(x, lengths, return_aux=True)
        valid = torch.arange(lp.shape[1])[None] < m.output_lengths(lengths)[:, None]
        (lp[valid].logsumexp(-1).sum() * 0 + (lp[valid] * torch.linspace(-1, 1, 42)).sum() + key[valid].sum()).backward()
        outs.append(lp[valid].detach())
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert torch.allclose(outs[0], outs[1], atol=1e-4), (outs[0] - outs[1]).abs().max()
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-3, rtol=1e-3), (n, (grads[0][n] - grads[1][n]).abs().max())
