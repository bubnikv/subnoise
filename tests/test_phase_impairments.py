"""--phase-prob: keyed oscillator, oscillator wander and frequency steps, in both simulators (off by default)."""
import dataclasses

import numpy as np

from subnoise import sim_cpp
from subnoise.config import FeatureConfig
from subnoise.features import stft_complex
from subnoise.sim.channel import ChannelModel
from subnoise.sim.morse import KeyerStyle
from subnoise.sim.receiver import ReceiverConfig
from subnoise.sim.scene import NoiseConfig, SceneConfig, Station, TxImpairments, random_scene_config, render_scene

F = FeatureConfig(min_freq_hz=737.5, max_freq_hz=862.5)


def scene(**tx):
    st = Station(style=KeyerStyle(wpm=15), pitch_hz=800.0, snr_db=40.0, channel=ChannelModel("static"),
                 tx=TxImpairments(**tx), lead_s=0.5, text="TEST TEST TEST")
    return SceneConfig(duration_s=6.0, target=st, noise=NoiseConfig(), receiver=ReceiverConfig(agc=False))


def centre_phase_rate(audio, a, b, level=0.5):
    z = stft_complex(audio.astype(np.float32), F)[a:b, 5]
    on = np.abs(z) > level * np.abs(z).max()
    d = z[1:] * np.conj(z[:-1])
    return np.angle(d[on[1:] & on[:-1]]), on


def test_python_and_cpp_render_the_impairments():
    for render in ("py", "cpp"):
        def audio(**tx):
            cfg = scene(**tx)
            if render == "py":
                return render_scene(cfg, np.random.default_rng(1)).audio[0]
            return sim_cpp.render(cfg, 1, keep_audio=True)[2][0]
        base = audio()
        step = audio(step_hz=5.0, step_t=3.0)
        r0, _ = centre_phase_rate(base, 0, 400)
        r1, _ = centre_phase_rate(step, 220, 400, 0.9)   # after 3 s (frame 200), mark centres
        assert abs(np.median(r0)) < 0.02                  # on 800 Hz: no rotation
        assert abs(np.median(r1) / (2 * np.pi * 0.015) - 5.0) < 0.3, render
        reset = audio(phase_reset=True)

        def spread(x):                                    # 1 - |mean phasor| over the marks' frames
            z = stft_complex(x.astype(np.float32), F)[:, 5]
            on = np.abs(z) > 0.5 * np.abs(z).max()
            return 1 - np.abs(np.mean(z[on] / np.abs(z[on])))
        assert spread(base) < 0.05 < 0.3 < spread(reset)  # one phase throughout, unless the oscillator restarts
        mb, mr = np.abs(stft_complex(base, F)).sum(), np.abs(stft_complex(reset, F)).sum()
        assert abs(mr / mb - 1) < 0.05                    # magnitudes barely change


def test_scene_draws():
    n = {"reset": 0, "wander": 0, "step": 0}
    for seed in range(400):
        t = random_scene_config(np.random.default_rng(seed), p_phase=1.0, p_empty=0.0).target
        n["reset"] += t.tx.phase_reset
        n["wander"] += t.tx.phase_noise_hz > 0
        n["step"] += t.tx.step_hz != 0
        assert t.tx.phase_reset or t.tx.phase_noise_hz > 0 or t.tx.step_hz != 0
    assert 0.25 < n["reset"] / 400 < 0.45 and 0.2 < n["step"] / 400 < 0.4 and n["wander"] / 400 > 0.45
    base = random_scene_config(np.random.default_rng(7))
    assert dataclasses.asdict(base) == dataclasses.asdict(random_scene_config(np.random.default_rng(7), p_phase=0.0))


def test_cpp_stream_with_phase_prob_runs():
    st = sim_cpp.CppStream(seed=2, batch=8, threads=1, p_phase=1.0, feat_repr="logpolar")
    f = next(iter(st))[0]
    assert f.shape[1] == 3 and np.isfinite(f.numpy()).all()
