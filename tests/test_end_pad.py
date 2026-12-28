"""end_pad: past-the-end frames appended at a real stream end, outputs dropped (subnoise/model.py)."""
import torch

from subnoise.config import ModelConfig
from subnoise.model import NarrowConformer


def _model(end_pad):
    c = ModelConfig()
    c.input_norm, c.frontend_norm, c.pos_enc = "running", "batch", "rel"
    c.in_channels, c.d_model, c.ff_dim, c.n_layers = 2, 32, 64, 2
    c.attn_left, c.attn_right = 20, 4
    c.aux_heads = True
    c.end_pad = end_pad
    torch.manual_seed(0)
    return NarrowConformer(c).eval()


def test_shapes_and_interior_unchanged():
    m0, m1 = _model(0), _model(8)
    m1.load_state_dict(m0.state_dict())
    x = torch.randn(2, 2, 101, 3)
    with torch.no_grad():
        a, ka, _ = m0(x, return_aux=True)
        b, kb, _ = m1(x, return_aux=True)
    assert a.shape == b.shape and ka.shape == kb.shape
    # far from the end (beyond the stacked look-ahead) the pad changes nothing
    assert torch.allclose(a[:, :30], b[:, :30], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-4)
    with torch.no_grad():   # a cut end (edges[1] False): no pad
        c, _, _ = m1(x, return_aux=True, edges=(True, False))
    assert torch.allclose(a, c, atol=1e-6)


def test_lengths_place_pad_per_row():
    m = _model(8)
    x = torch.randn(2, 2, 101, 3)
    x[1, :, 81:] = 0.0
    with torch.no_grad():
        full = m(x[1:2, :, :81])
        both = m(x, lengths=torch.tensor([101, 81]))
    n = full.shape[1]
    assert torch.allclose(full[0], both[1, :n], atol=1e-5)
