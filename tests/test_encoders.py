"""TCN and GRU encoders (cheap M1 candidates): shapes, causality with bounded look-ahead, streaming equality."""
import torch

from subnoise.config import ModelConfig
from subnoise.model import NarrowConformer
from subnoise.streaming import stream_forward

ST = dict(in_channels=2, input_norm="running", frontend_norm="batch", pos_enc="none", aux_heads=True)


def _m(**kw):
    torch.manual_seed(0)
    return NarrowConformer(ModelConfig(**{**ST, **kw})).eval()


def _changed_from(m, T=400, t_change=500):
    """First output frame that changes when the input changes from input frame t_change on."""
    x = torch.randn(1, 2, T * 2, 3)
    y = x.clone()
    y[:, :, t_change:] += torch.randn_like(y[:, :, t_change:])
    with torch.no_grad():
        a, b = m(x), m(y)
    diff = (a - b).abs().amax(-1)[0] > 1e-6
    return int(diff.nonzero()[0]) if diff.any() else None


def test_tcn_causal_and_lookahead():
    m = _m(encoder="tcn")
    lp, key, snr = m(torch.randn(2, 2, 801, 3), return_aux=True)
    assert lp.shape == (2, 401, 42) and key.shape == (2, 401)
    # input frame 500 is output frame 250; the front end reads 2 output frames ahead
    assert _changed_from(m) >= 250 - 2
    m2 = _m(encoder="tcn", tcn_lookahead=10)
    assert 250 - 12 - 1 <= _changed_from(m2) < 250 - 2
    assert m.receptive_field()[1] == 2 and m2.receptive_field()[1] == 12


def test_tcn_streams_equal_one_pass():
    m = _m(encoder="tcn", tcn_lookahead=6)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_var.uniform_(0.5, 2.0)
        x = torch.randn(1, 2, 3001, 3)
        full = m(x)
        st = stream_forward(m, x, chunk=200)
    assert m.stream_ready
    assert (full - st).abs().max() < 1e-4


def test_gru_shapes_and_causality():
    m = _m(encoder="gru", n_layers=1)
    assert m(torch.randn(1, 2, 801, 3)).shape == (1, 401, 42)
    assert _changed_from(m) >= 250 - 2


def test_tcn_is_cheap():
    m = _m(encoder="tcn")
    enc = sum(p.numel() for p in m.encoder.parameters())
    assert enc < 30_000           # 6 blocks x (64 x 5 depthwise + 64 x 64 pointwise + norms)


def test_tcn_receptive_field_reports_the_applied_lookahead():
    m = _m(encoder="tcn", tcn_blocks=2, tcn_kernel=5, tcn_lookahead=33)   # spans 4 + 8 = 12 < 33
    past, future = m.receptive_field()
    assert future == 2 + 12 and past == 2 + 12 - 12
