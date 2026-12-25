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


def _check(m, tmp_path, T=333, blocks=(1, 7, 16, 64), lib="opt"):
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    blob = tmp_path / "m.dcws"
    export(m, str(blob))
    k = StreamKernel(str(blob), lib)
    x = np.abs(np.random.default_rng(1).normal(size=(2, T, 3))).astype(np.float32)
    with torch.no_grad():
        lp_ref, key_ref, _ = m(torch.from_numpy(x)[None], return_aux=True)
    lp_ref, key_ref = lp_ref[0].numpy(), key_ref[0].numpy()
    for blk in blocks:
        lp, key = k.run(x.transpose(1, 0, 2), block=blk)
        assert lp.shape == lp_ref.shape
        assert np.abs(lp - lp_ref).max() < 1e-3, blk
        assert np.abs(key - key_ref).max() < 1e-3, blk


@pytest.mark.parametrize("lib", ["opt", "generic", "ref"])
def test_matches_pytorch_d64(tmp_path, lib):
    _check(_model(), tmp_path, lib=lib)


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


def test_magnitude_input_matches_running_normalize(tmp_path):
    """The kernel's own running normalisation (q90 / q20 by selection, every 8 frames, warm-up) = features'."""
    from subnoise.config import FeatureConfig
    from subnoise.export_stream import export
    from subnoise.features import running_normalize
    from subnoise.kernel_stream import StreamKernel
    m = _model()
    export(m, str(tmp_path / "m.dcws"))
    k = StreamKernel(str(tmp_path / "m.dcws"))
    rng = np.random.default_rng(3)
    for T in (40, 67, 500, 1501):
        mag = np.abs(rng.normal(size=(T, 3)) + 1j * rng.normal(size=(T, 3))).astype(np.float32)
        mag[T // 3:T // 2, 1] *= 30.0                       # a keyed stretch: the level must follow
        feats = running_normalize(mag, FeatureConfig(normalization="running"))
        with torch.no_grad():
            lp_ref, key_ref, _ = m(torch.from_numpy(feats)[None], return_aux=True)
        lp, key = k.run(mag, block=13, mag=True)
        assert np.abs(lp - lp_ref[0].numpy()).max() < 2e-3, T
        assert np.abs(key - key_ref[0].numpy()).max() < 2e-3, T


def test_many_channels_equal_one_at_a_time(tmp_path):
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    m = _model()
    export(m, str(tmp_path / "m.dcws"))
    k = StreamKernel(str(tmp_path / "m.dcws"))
    rng = np.random.default_rng(4)
    xs = [np.abs(rng.normal(size=(T, 2, 3))).astype(np.float32) for T in (5, 100, 333, 640, 1, 77, 400)]
    multi = k.run_multi(xs, block=16)
    for x, (lp, key) in zip(xs, multi):
        lp1, key1 = k.run(x, block=16)
        assert lp.shape == lp1.shape and np.abs(lp - lp1).max() < 1e-5 and np.abs(key - key1).max() < 1e-5
