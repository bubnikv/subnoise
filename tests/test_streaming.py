"""Streaming options: the custom attention path equals nn.MultiheadAttention's, and a stream-ready model's
output is independent of the window (crops with receptive-field margins = one pass), so it can be reused."""
import numpy as np
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.eval.decoder import Decoder
from subnoise.eval.stitch import StitchCfg
from subnoise.model import NarrowConformer
from subnoise.streaming import stream_forward

STREAM = dict(in_channels=2, input_norm="running", frontend_norm="batch", pos_enc="rel", edge_taper=33,
              attn_left=20, attn_right=5, aux_heads=True)


def randomise(m):
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "rel_bias" in name or name == "edge":
                p.normal_(0, 0.5)
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3)
                mod.running_var.uniform_(0.5, 2.0)
    return m.eval()


def test_custom_attention_equals_mha():
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig(pos_enc="none")).eval()
    x = torch.randn(2, 57, 64)
    blk = m.encoder[0]
    with torch.no_grad():
        ref = blk(x)
        cus = blk(x, None, torch.zeros(57, 57))
    assert torch.allclose(ref, cus, atol=1e-5)


def test_band_and_receptive_field():
    m = randomise(NarrowConformer(ModelConfig(**STREAM)))
    assert m.stream_ready and m.receptive_field() == (2 + 3 * (20 + 7), 2 + 3 * (5 + 7))
    x = torch.randn(1, 2, 801, 3)
    y = x.clone()
    y[:, :, :200] += 3.0                      # change input frames < 200 = output frames < 100
    with torch.no_grad():
        a, b = m(x), m(y)
    past = m.receptive_field()[0]
    j = 100 + past + 1                        # beyond the change's reach
    assert torch.allclose(a[:, j:], b[:, j:], atol=1e-5) and not torch.allclose(a[:, 100:j], b[:, 100:j])


@pytest.mark.parametrize("chunk", [37, 150])
def test_stream_forward_equals_one_pass(chunk):
    m = randomise(NarrowConformer(ModelConfig(**STREAM)))
    x = torch.randn(2, 2, 1601, 3)
    with torch.no_grad():
        lp, key, _ = m(x, return_aux=True)
    slp, skey = stream_forward(m, x, chunk=chunk, return_aux=True)
    assert slp.shape == lp.shape
    assert (slp - lp).abs().max() < 1e-4 and (skey - key).abs().max() < 1e-4


def test_window_dependent_model_is_not_reusable():
    cfg = dict(STREAM, pos_enc="abs")         # absolute position: crops differ from the one pass
    m = randomise(NarrowConformer(ModelConfig(**cfg)))
    assert not m.stream_ready
    x = torch.randn(1, 2, 1601, 3)
    with torch.no_grad():
        lp = m(x)
    assert (stream_forward(m, x, chunk=150) - lp).abs().max() > 1e-3


def test_onepass_decoder_runs():
    m = randomise(NarrowConformer(ModelConfig(**STREAM)))
    rng = np.random.default_rng(0)
    mags = [np.abs(rng.normal(size=(n, 11))).astype(np.float32) for n in (900, 900, 1300)]
    out = Decoder(m, device="cpu", stitch=StitchCfg(gap_rule="silence"), stream=True).decode_many(mags)
    assert len(out) == 3 and all(isinstance(s, str) for s in out)
    d = Decoder(m, device="cpu", stitch=StitchCfg(), stream=True)
    assert len(d.decode_many(mags, [5, None, 5])) == 3                  # a fixed line bin (selectivity group)
    with pytest.raises(ValueError):
        Decoder(NarrowConformer(ModelConfig()), device="cpu", stream=True)
