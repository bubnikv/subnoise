"""The streaming kernel (libdcws.so) equals one PyTorch forward pass over the whole stream."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.model import NarrowConformer

ROOT = Path(__file__).resolve().parents[1]
ST = dict(in_channels=2, input_norm="running", frontend_norm="batch", pos_enc="rel", attn_left=20, attn_right=5,
          aux_heads=True)


@pytest.fixture(scope="module", autouse=True)
def build():
    subprocess.run([str(ROOT / "engine/kernel/stream/build.sh")], check=True, capture_output=True)


def _model(**kw):
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig(**{**ST, **kw}))
    with torch.no_grad():                 # non-trivial BatchNorm statistics and relative bias
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.2, 0.2)
        for b in m.encoder:
            b.rel_bias.normal_(0, 0.5)
    return m.eval()


def _check(m, tmp_path, T=333, blocks=(1, 7, 16, 64)):
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    blob = tmp_path / "m.dcws"
    export(m, str(blob))
    k = StreamKernel(str(blob))
    x = np.abs(np.random.default_rng(1).normal(size=(2, T, 3))).astype(np.float32)
    with torch.no_grad():
        lp_ref, key_ref, _ = m(torch.from_numpy(x)[None], return_aux=True)
    lp_ref, key_ref = lp_ref[0].numpy(), key_ref[0].numpy()
    for blk in blocks:
        lp, key = k.run(x.transpose(1, 0, 2), block=blk)
        assert lp.shape == lp_ref.shape
        assert np.abs(lp - lp_ref).max() < 1e-3, blk
        assert np.abs(key - key_ref).max() < 1e-3, blk


def test_matches_pytorch_d64(tmp_path):
    _check(_model(), tmp_path)


def test_matches_pytorch_d96(tmp_path):
    _check(_model(d_model=96, ff_dim=192), tmp_path, blocks=(16,))


def test_short_and_odd_streams(tmp_path):
    m = _model()
    for T in (1, 2, 3, 30, 51):
        _check(m, tmp_path, T=T, blocks=(16,))


def test_run13_s4(tmp_path):
    ck = ROOT / "checkpoints/run13_s4/best.pt"
    if not ck.exists():
        pytest.skip("no run13_s4")
    from subnoise.export_stream import load_ckpt
    _check(load_ckpt(str(ck)), tmp_path, T=1200, blocks=(16,))
