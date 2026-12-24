"""Coherent input (track B): csim's complex features = the numpy reference, the coherent bank ignores the
absolute phase, the decoder's complex path, and the phase-stress / selectivity eval groups."""
import numpy as np
import pytest
import torch

from subnoise import _csim
from subnoise.config import FeatureConfig, ModelConfig
from subnoise.eval.conditions import conditions
from subnoise.eval.decoder import WIDE, Decoder
from subnoise.eval.overs import render_over, snr500_amplitude
from subnoise.features import audio_to_features, stft_complex
from subnoise.model import NarrowConformer


@pytest.mark.parametrize("repr_", ["logpolar", "linear"])
def test_csim_matches_numpy(repr_):
    rng = np.random.default_rng(0)
    t = np.arange(3200 * 4) / 3200
    audio = (rng.standard_normal(t.size) + 0.8 * np.cos(2 * np.pi * 804.0 * t + 1.0)).astype(np.float32)
    ref = audio_to_features(audio, FeatureConfig(input_repr=repr_))          # [3, T, 3]
    got = _csim.features(audio, 0, {"logpolar": 1, "linear": 2}[repr_])
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 2e-4
    assert np.allclose(_csim.features(audio, 0, 0), ref[0], atol=2e-4)   # channel 0 = the magnitude input


def test_phase_carries_the_offset():
    t = np.arange(3200 * 2) / 3200
    f = audio_to_features(np.cos(2 * np.pi * 805.0 * t).astype(np.float32), FeatureConfig(input_repr="linear"))
    z = f[1, :, 1] + 1j * f[2, :, 1]                                        # centre bin, 800 Hz
    rot = np.angle(z[11:-10] * np.conj(z[10:-11])).mean() / (2 * np.pi * 0.015)
    assert abs(rot - 5.0) < 0.05                                             # rotates at the offset from 800 Hz


def test_coherent_bank_ignores_absolute_phase():
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig(in_channels=3, input_repr="linear", coh_bank=16)).eval()
    x = torch.randn(2, 3, 401, 3)
    th = 1.234
    y = x.clone()
    y[:, 1] = np.cos(th) * x[:, 1] - np.sin(th) * x[:, 2]
    y[:, 2] = np.sin(th) * x[:, 1] + np.cos(th) * x[:, 2]
    with torch.no_grad():
        assert torch.allclose(m(x), m(y), atol=1e-4)


def test_decoder_complex_path():
    c = next(c for c in conditions() if c.group == "speed" and c.label == "25 WPM")
    ov = render_over(c, 0)
    z = (snr500_amplitude(10) * stft_complex(ov.signal, WIDE) + stft_complex(ov.noise, WIDE)).astype(np.complex64)
    mag_model = NarrowConformer(ModelConfig()).eval()
    d = Decoder(mag_model, device="cpu")
    assert not d.wants_complex and d.decode_many([z]) == d.decode_many([np.abs(z)])
    for kw in ({"input_repr": "logpolar"}, {"input_repr": "linear", "coh_bank": 8}):
        dc = Decoder(NarrowConformer(ModelConfig(in_channels=3, **kw)).eval(), device="cpu")
        assert dc.wants_complex and isinstance(dc.decode_many([z], [5])[0], str)
        with pytest.raises(ValueError):
            dc.decode_many([np.abs(z)])


def test_phase_and_selectivity_groups():
    cs = {(c.group, c.label): c for c in conditions()}
    assert sum(g == "phase" for g, _ in cs) == 10 and sum(g == "selectivity" for g, _ in cs) == 8
    steady = render_over(cs[("phase", "25 WPM, steady")], 3)
    for lab in ("osc restart", "FM walk 3 Hz", "step 6 Hz"):
        ov = render_over(cs[("phase", f"25 WPM, {lab}")], 3)
        assert ov.ref == steady.ref and np.allclose(np.abs(ov.noise - steady.noise), 0)
        assert not np.allclose(ov.signal, steady.signal, atol=1e-3)         # same keying, other phase
        e1 = np.abs(stft_complex(ov.signal, WIDE)).sum()
        e0 = np.abs(stft_complex(steady.signal, WIDE)).sum()
        assert 0.7 < e1 / e0 < 1.3                                           # about the same energy in band
    sel = cs[("selectivity", "+30 Hz, +6 dB")]
    ov = render_over(sel, 1)
    assert sel.fixed_bin == 5 and ov.signal.std() > 1.5 * render_over(cs[("phase", "25 WPM, steady")], 1).signal.std()


def test_diversity_overs_and_oracle_combining():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("eval_bench", Path(__file__).resolve().parents[1] / "scripts/eval_bench.py")
    eb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eb)
    cs = {(c.group, c.label): c for c in conditions()}
    one = render_over(cs[("speed", "25 WPM")], 4)
    for lab in ("25 WPM, steady", "25 WPM, flat 1 Hz"):
        c = cs[("diversity", lab)]
        ov = render_over(c, 4)
        assert ov.signal.shape[0] == 2 and ov.noise.shape == ov.signal.shape and ov.gain.shape == ov.signal.shape
        single = render_over(__import__("dataclasses").replace(c, n_ant=1), 4)
        assert np.allclose(ov.signal[0], single.signal) and np.allclose(ov.noise[0], single.noise)
    c = cs[("diversity", "25 WPM, steady")]
    ov = render_over(c, 4)
    S = stft_complex(ov.signal, WIDE)
    g = ov.gain[:, ::48][:, :S.shape[-2]]
    sig_mrc = np.abs(eb.combine(S, g, "oracle")).max()
    assert abs(sig_mrc / np.abs(S[0]).max() - np.sqrt(2)) < 0.05          # coherent: +3 dB of amplitude^2
    Nn = stft_complex(ov.noise, WIDE)
    assert abs(np.std(eb.combine(Nn, g, "oracle")) / np.std(Nn[0]) - 1) < 0.05   # noise unchanged
    assert one.ref  # the one-antenna groups are untouched (antenna 0 = n_ant 1)
