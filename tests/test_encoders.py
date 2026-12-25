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


MR = dict(encoder="conformer", pos_enc="rel", attn_left=40, attn_right=6, n_layers=4, layer_rates="1,2,2,1")


def test_multirate_shapes_and_receptive_field():
    m = _m(**MR)
    lp, key, snr = m(torch.randn(2, 2, 801, 3), return_aux=True)
    assert lp.shape == (2, 401, 42)
    lp2 = m(torch.randn(1, 2, 799, 3))                  # odd output length: the last pair padded
    assert lp2.shape == (1, 400, 42)
    past, future = m.receptive_field()
    first = _changed_from(m, T=400, t_change=500)       # input frame 500 = output frame 250
    assert first is not None and first >= 250 - future - 1


def test_multirate_stream_forward_equals_one_pass():
    m = _m(**MR)
    x = torch.randn(1, 2, 1801, 3)
    with torch.no_grad():
        full = m(x)
    crops = stream_forward(m, x, chunk=137)
    assert torch.allclose(full, crops, atol=1e-4)


def test_multirate_starts_as_average():
    m = _m(**MR)
    blk = m.encoder[1]
    z = torch.randn(1, 6, 64)
    d = blk.down(z.reshape(1, 3, 128))
    assert torch.allclose(d, z.reshape(1, 3, 2, 64).mean(2), atol=1e-6)


def test_band_counts_in_block_frames():
    m = _m(**MR)
    b1, b2 = m._band(60, "cpu"), m._band(25, "cpu", 2)
    assert torch.isfinite(b1[50, 10]) and torch.isinf(b1[50, 9])        # 40 back
    assert torch.isfinite(b1[50, 56]) and torch.isinf(b1[50, 57])       # 6 ahead
    assert torch.isfinite(b2[22, 2]) and torch.isinf(b2[22, 1])        # 20 back
    assert torch.isfinite(b2[10, 13]) and torch.isinf(b2[10, 14])      # ceil(6 / 2) = 3 ahead
