"""--edge-prob: training clips cut tight, the first mark at the window start or the last mark at its end
(C++ and Python simulators), as real off-air clips are cut."""
import dataclasses

import numpy as np

from subnoise import sim_cpp
from subnoise.sim.channel import ChannelModel
from subnoise.sim.morse import KeyerStyle
from subnoise.sim.receiver import ReceiverConfig
from subnoise.sim.scene import NoiseConfig, SceneConfig, Station, TxImpairments, random_scene_config, render_scene


def scene(**kw):
    st = Station(style=KeyerStyle(wpm=20), pitch_hz=800.0, snr_db=40.0, channel=ChannelModel("static"),
                 tx=TxImpairments(), text="CQ TEST DL1ABC", **kw)
    return SceneConfig(duration_s=12.0, target=st, noise=NoiseConfig(), receiver=ReceiverConfig(agc=False))


def last_keydown_s(audio, fs=3200):
    a = np.abs(audio)
    on = np.flatnonzero(np.convolve(a, np.ones(64) / 64, "same") > 0.5 * a.max())
    return on[-1] / fs, on[0] / fs


def test_end_margin_moves_the_text_to_the_end():
    for render in ("py", "cpp"):
        cfg = scene(lead_s=0.5, end_margin_s=0.01)
        if render == "py":
            r = render_scene(cfg, np.random.default_rng(1)); audio, label = r.audio[0], r.target_text
        else:
            out = sim_cpp.render(cfg, 1, keep_audio=True); audio, label = out[2][0], out[1]
        last, first = last_keydown_s(audio)
        assert 12.0 - last < 0.06, (render, last)          # the last mark ends within ~10 ms (+ ramp) of the end
        assert first > 1.0                                  # the text was shifted right
        assert label == "CQ TEST DL1ABC", (render, label)   # the last character is complete and labelled


def test_start_edge_and_scene_draws():
    n_start = n_end = 0
    for seed in range(400):
        t = random_scene_config(np.random.default_rng(seed), p_edge=1.0, p_empty=0.0).target
        if t.end_margin_s is not None:
            n_end += 1; assert 0 <= t.end_margin_s <= 0.03
        elif t.lead_s <= 0.03:
            n_start += 1
    assert 120 < n_start and 120 < n_end
    a, b = random_scene_config(np.random.default_rng(5)), random_scene_config(np.random.default_rng(5), p_edge=0.0)
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


def test_cpp_stream_edge_clips():
    st = sim_cpp.CppStream(seed=4, batch=64, threads=2, p_edge=1.0, p_empty=0.0)
    f, t, n, s, k, si = next(iter(st))
    k = np.nan_to_num(k.numpy())
    edge = ((k[:, :2] > 0.5).any(1) | (k[:, -2:] > 0.5).any(1)).mean()   # key down in the first or last 60 ms
    assert edge > 0.6, edge
