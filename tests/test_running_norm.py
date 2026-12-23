"""The running input normalisation (track B, B1): csim against the numpy reference, scale invariance,
shapes through the simulator and the eval decoder."""
import numpy as np
import pytest
import torch

from subnoise import sim_cpp
from subnoise.config import FeatureConfig, ModelConfig
from subnoise.features import audio_to_features, running_normalize

pytestmark = pytest.mark.skipif(not sim_cpp.available(), reason="csim not built")
C = sim_cpp._csim if sim_cpp.available() else None
RUN = FeatureConfig(normalization="running")


def _keyed(rng, n=3200 * 12, snr_amp=0.3):
    t = np.arange(n) / 3200
    gate = (np.sin(2 * np.pi * 1.3 * t) > 0.2) & (t > 4)          # key-down only after 4 s
    return (rng.standard_normal(n) + snr_amp * gate * np.cos(2 * np.pi * 800 * t)).astype(np.float32)


def test_csim_matches_numpy():
    rng = np.random.default_rng(0)
    mag = np.abs(rng.standard_normal((900, 3)) + 3 * (rng.random((900, 3)) < 0.3)).astype(np.float32)
    ref = running_normalize(mag, RUN)
    out = C.normalize_running(np.ascontiguousarray(mag))
    assert out.shape == (2, 900, 3)
    np.testing.assert_allclose(out, ref, atol=2e-5, rtol=1e-5)
    audio = _keyed(rng)
    np.testing.assert_allclose(C.features(audio, 1), audio_to_features(audio, RUN), atol=2e-4, rtol=1e-4)


def test_scale_invariant_and_gain_channel():
    rng = np.random.default_rng(1)
    audio = _keyed(rng, snr_amp=3.0)
    a, b = C.features(audio, 1), C.features(audio * 37.0, 1)
    np.testing.assert_allclose(a, b, atol=2e-4)
    g = a[1, :, 0]
    fps = 3200 / 48
    assert abs(np.median(g[int(1.5 * fps):int(3.5 * fps)])) < 0.3          # noise only: level ~ floor
    assert np.median(g[int(8 * fps):]) > 1.0                               # a strong keyed signal raises it


def test_render_and_stream_shapes():
    from subnoise.sim.scene import random_scene_config
    cfg = random_scene_config(np.random.default_rng(2), 0.5)
    f1 = sim_cpp.render(cfg, 5)[0]
    f2 = C.render(sim_cpp.spec(cfg, np.random.default_rng(3)), 5, False, 1)[0]
    assert f1.shape[0] == 1 and f2.shape == (2,) + f1.shape[1:]
    st = sim_cpp.CppStream(seed=1, batch=4, threads=2, depth=1, feat_norm="running")
    feats = next(iter(st))[0]
    assert tuple(feats.shape[:2]) == (4, 2) and feats.shape[-1] == 3


def test_decoder_with_running_model():
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.eval.overs import Condition, render_over, snr500_amplitude
    from subnoise.features import stft_magnitude
    from subnoise.model import NarrowConformer
    m = NarrowConformer(ModelConfig(in_channels=2, input_norm="running", aux_heads=True)).eval()
    o = render_over(Condition("t", "t"), 1)
    mag = stft_magnitude((snr500_amplitude(10.0) * o.signal + o.noise).astype(np.float32), WIDE)
    o2 = render_over(Condition("t", "t", wpm=12), 2)       # another length: windows of two lengths in a batch
    mag2 = stft_magnitude((snr500_amplitude(10.0) * o2.signal + o2.noise).astype(np.float32), WIDE)
    from subnoise.eval.decoder import Stitch
    assert len(Decoder(m, device="cpu", stitch=Stitch()).decode_many([mag, mag2])) == 2
    for rule in ("blank", "silence"):
        from subnoise.eval.stitch import StitchCfg
        out = Decoder(m, device="cpu", stitch=StitchCfg(gap_rule=rule)).decode_many([mag, mag])
        assert len(out) == 2 and isinstance(out[0], str)
