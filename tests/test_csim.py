"""The C++ simulator against the Python reference (skipped when subnoise._csim is not built)."""
import math
from dataclasses import asdict

import numpy as np
import pytest

from subnoise import sim_cpp
from subnoise.config import FeatureConfig
from subnoise.features import audio_to_features
from subnoise.sim.morse import KeyerStyle, key_text
from subnoise.sim.receiver import ReceiverConfig, receive

pytestmark = pytest.mark.skipif(not sim_cpp.available(), reason="subnoise._csim not built (csim/build.sh)")
C = sim_cpp._csim


def _audio(seed=0, n=3200 * 12):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 3200
    key = (np.floor(t / 0.25) % 2 == 0)
    return (rng.standard_normal(n) + 2.0 * key * np.sin(2 * np.pi * 801 * t)).astype(np.float32)


def test_features_match_python():
    a = _audio()
    np.testing.assert_allclose(C.features(a), audio_to_features(a, FeatureConfig())[0], atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("cfg", [
    ReceiverConfig(),
    ReceiverConfig(agc=False, clip_level=None, adc_bits=None),
    ReceiverConfig(filter_low_hz=700, filter_high_hz=900, agc_decay_ms=80, agc_hang_ms=200, clip_level=0.6, adc_bits=8),
    ReceiverConfig(blanker_threshold=4.0, adc_bits=24),
])
def test_receiver_matches_python(cfg):
    a = _audio(1) * 0.1
    a[::997] += 30.0   # impulses for the blanker
    rx = {k: (v if v is not None else math.nan) for k, v in asdict(cfg).items()}
    rx["adc_bits"] = cfg.adc_bits or 0
    got = C.receive(a, rx, 3200.0)
    want = receive(a[None].copy(), 3200, cfg, np.random.default_rng(0))[0]
    lsb = 2.0 ** -(cfg.adc_bits - 1) if cfg.adc_bits else 0.0
    assert np.mean(np.abs(got - want) <= 1e-4 + lsb * 1.01) > 0.999


def test_keying_matches_python_without_randomness():
    for wpm, rise, ramp in ((12, 5.0, "cosine"), (30, 2.0, "blackman_harris"), (45, 0.3, "hard")):
        s = KeyerStyle(wpm=wpm, keyer="paddle", jitter=0.0, speed_drift=0.0, rise_ms=rise, ramp=ramp)
        k = key_text("CQ DE OK1IAK 5NN", s, 3200, np.random.default_rng(0), lead_s=0.3, total_s=10.0)
        env, gate = C.key_text("CQ DE OK1IAK 5NN", sim_cpp.style_dict(s), 3200, 0, 0.3, 10.0)
        np.testing.assert_array_equal(gate.astype(bool), k.gate)
        np.testing.assert_allclose(env, k.envelope, atol=1e-6)


def test_estimate_duration_matches_python():
    from subnoise.sim.morse import estimate_duration
    s = KeyerStyle(wpm=23, weight=3.3, char_gap=3.6, word_gap=7.9, farnsworth_wpm=15)
    assert abs(C.estimate_duration("TEST DE W1AW 73", sim_cpp.style_dict(s)) - estimate_duration("TEST DE W1AW 73", s)) < 1e-9


@pytest.mark.parametrize("spread", [0.1, 1.0, 10.0])
def test_doppler_power_and_correlation(spread):
    fs = 50.0 if spread < 5 else 400.0
    n = int(fs * (2000 / spread if spread < 5 else 300))
    zs = [C.doppler(n, fs, spread, s) for s in range(4)]
    z = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in zs])
    assert abs(np.mean(np.abs(z) ** 2) - 1.0) < 0.1
    sig = spread / 2
    for lag_s in (0.1 / spread, 0.3 / spread):
        k = int(round(lag_s * fs))
        rho = np.mean([abs(np.mean((x[k:, 0] + 1j * x[k:, 1]) * np.conj(x[:-k, 0] + 1j * x[:-k, 1])))
                       for x in zs])
        assert abs(rho - math.exp(-2 * math.pi ** 2 * sig ** 2 * (k / fs) ** 2)) < 0.06


def test_render_snr_and_label():
    from subnoise.sim.channel import ChannelModel
    from subnoise.sim.scene import SceneConfig, Station
    cfg = SceneConfig(target=Station(text="CQ CQ DE OK1IAK OK1IAK K", style=KeyerStyle(wpm=25, jitter=0.0),
                                     snr_db=10.0, channel=ChannelModel("static"), lead_s=0.5),
                      receiver=ReceiverConfig(filter_low_hz=50, filter_high_hz=1550, agc=False, clip_level=None,
                                              adc_bits=None))
    feats, label, audio, key, snr = sim_cpp.render(cfg, 3, keep_audio=True)
    from subnoise.sim.scene import render_scene
    assert label == render_scene(cfg, np.random.default_rng(0)).target_text   # the same fit, no jitter
    assert feats.shape == (1, 801, 3)
    # the tone stands 10 dB over the noise in 500 Hz: compare the 800 Hz bin's power key-down/key-up
    spec = np.abs(np.fft.rfft(audio[0])) ** 2
    f = np.fft.rfftfreq(audio.shape[1], 1 / 3200)
    tone = spec[(f > 790) & (f < 810)].sum()
    noise = np.median(spec[(f > 1000) & (f < 1500)]) * np.sum((f > 790) & (f < 810))
    assert tone > 10 * noise


def _py_stats(n, d):
    import subnoise.sim.scene as sc
    rng = np.random.default_rng(5)
    rows = []
    for _ in range(n):
        c = sc.random_scene_config(rng, d)
        t = c.target
        rows.append(dict(has_target=t is not None, faded=bool(c.target.channel.paths) if t else None,
                         cut=(not t.fit) if t else None, n_qrm=len(c.qrm), agc=c.receiver.agc,
                         bits8=c.receiver.adc_bits == 8, snr=t.snr_db if t else None,
                         wpm=t.style.wpm if t else None, straight=(t.style.keyer == "straight") if t else None,
                         noisy=c.noise.qrn_rate_hz > 0 or c.noise.crackle_prob > 0 or c.noise.powerline_db is not None
                         or bool(c.noise.carriers or c.noise.ssb or c.noise.fsk) or c.noise.radar_db is not None))
    return rows


def _cpp_stats(n, d):
    rows = []
    for i in range(n):
        s = C.sample_scene(1000 + i, d)
        rows.append(dict(has_target=s["has_target"], faded=s["n_paths"] > 0, cut=not s["fit"], n_qrm=s["n_qrm"],
                         agc=s["agc"], bits8=s["adc_bits"] == 8, snr=s["snr_db"], wpm=s["wpm"],
                         straight=s["keyer"] == 2, noisy=s["noisy"]))
    return rows


@pytest.mark.parametrize("d", [0.3, 1.0])
def test_sampler_matches_python(d):
    n = 4000
    py, cp = _py_stats(n, d), _cpp_stats(n, d)
    for key in ("has_target", "faded", "cut", "agc", "bits8", "straight", "noisy"):
        a = np.mean([r[key] for r in py if r[key] is not None])
        b = np.mean([r[key] for r in cp if r[key] is not None])
        tol = 4 * np.sqrt(max(a * (1 - a), 1e-4) / n * 2) + 0.005
        assert abs(a - b) < tol, (key, a, b)
    for key, tol in (("n_qrm", 0.12), ("snr", 0.8), ("wpm", 0.8)):
        a = np.mean([r[key] for r in py if r[key] is not None])
        b = np.mean([r[key] for r in cp if r[key] is not None])
        assert abs(a - b) < tol, (key, a, b)


def test_random_message_alphabet():
    from subnoise.config import CHAR_TO_INDEX
    for s in range(200):
        m = C.random_message(s)
        assert m and all(c in CHAR_TO_INDEX for c in m), m


def test_stream_is_deterministic_and_well_formed():
    a = sim_cpp.CppStream(seed=7, batch=8, threads=1, depth=2)
    b = sim_cpp.CppStream(seed=7, batch=8, threads=4, depth=6)
    ia, ib = iter(a), iter(b)
    for _ in range(3):
        fa, ta, la, sa, ka, xa = next(ia)
        fb, tb, lb, sb, kb, xb = next(ib)
        assert fa.shape == (8, 1, 801, 3)
        assert int(la.sum()) == ta.numel() and ta.min() >= 0 and ta.max() <= 40
        assert np.array_equal(fa.numpy(), fb.numpy()) and np.array_equal(ta.numpy(), tb.numpy())
        assert np.allclose(sa.numpy(), sb.numpy(), equal_nan=True)
        assert ka.shape == (8, 401) and np.array_equal(ka.numpy(), kb.numpy())
        assert np.allclose(xa.numpy(), xb.numpy(), equal_nan=True)


NOISES = {
    "qrn": dict(qrn_rate_hz=2.0, qrn_level_db=25.0),
    "crackle": dict(crackle_prob=3e-3, crackle_level_db=15.0),
    "powerline": dict(powerline_db=12.0, line_hz=50.0),
    "carrier": dict(carriers=[(950.0, 20.0)]),
    "ssb": dict(ssb=[(1100.0, 10.0)]),
    "rtty": dict(fsk=[(1000.0, 15.0, "rtty")]),
    "ft8": dict(fsk=[(1000.0, 15.0, "ft8")]),
    "radar": dict(radar_db=10.0),
}


@pytest.mark.parametrize("name", list(NOISES))
def test_noise_sources_match_python(name):
    from subnoise.sim.scene import NoiseConfig, add_noise
    nc = NoiseConfig(**NOISES[name])
    # QRN's crash energies are Pareto x Pareto, the power line's level is log-normal with sigma 12 dB in
    # power: their per-window statistics need many windows to settle
    n, seeds = 3200 * 12, 400 if name in ("qrn", "powerline") else 40
    py, cp = [], []
    for s in range(seeds):
        x = np.zeros((2, n), np.float32)
        add_noise(x, nc, 3200, np.random.default_rng(s))
        py.append(x)
        cp.append(C.noise_audio(sim_cpp.noise_dict(nc), n, 2, 3200.0, s))
    py, cp = np.stack(py), np.stack(cp)
    p_py, p_cp = np.median(np.mean(py ** 2, axis=(1, 2))), np.median(np.mean(cp ** 2, axis=(1, 2)))
    assert 0.75 < p_cp / p_py < 1.33, (p_py, p_cp)
    # the tail: per window, the share of samples beyond 3x that window's RMS; the median over windows
    def tail(x):
        rms = np.sqrt(np.mean(x ** 2, axis=(1, 2), keepdims=True)) + 1e-12
        return np.median(np.mean(np.abs(x) > 3 * rms, axis=(1, 2)))
    t_py, t_cp = tail(py), tail(cp)
    assert abs(t_cp - t_py) < 0.2 * max(t_py, 1e-3) + 2e-4, (t_py, t_cp)


def test_full_scene_renders_everything():
    from subnoise.sim.scene import random_scene_config
    rng = np.random.default_rng(9)
    for i in range(30):
        cfg = random_scene_config(rng, 1.0, force={"impulses", "interferers", "powerline", "qrm_near"})
        feats, label, _, key, snr = sim_cpp.render(cfg, i, rng)
        assert feats.shape == (1, 801, 3) and np.all(np.isfinite(feats))


@pytest.mark.parametrize("p", [0.0, 0.5])
def test_agc_share_is_configurable(p):
    from subnoise.sim.scene import random_scene_config
    rng = np.random.default_rng(3)
    py = np.mean([random_scene_config(rng, 1.0, p_agc=p).receiver.agc for _ in range(2000)])
    cp = np.mean([C.sample_scene(i, 1.0, p_agc=p)["agc"] for i in range(2000)])
    assert abs(py - p) < 0.04 and abs(cp - p) < 0.04, (py, cp)


def test_truth_targets():
    from subnoise.sim.channel import ChannelModel, PRESETS
    from subnoise.sim.scene import SceneConfig, Station
    rx = ReceiverConfig(agc=False, clip_level=None, adc_bits=None)
    st = Station(text="CQ CQ DE OK1IAK K", style=KeyerStyle(wpm=20, jitter=0.0), snr_db=7.0,
                 channel=ChannelModel("static"), lead_s=1.0)
    feats, label, _, key, snr = sim_cpp.render(SceneConfig(target=st, receiver=rx), 1)
    assert key.shape == (401,) and np.allclose(snr, 7.0, atol=1e-3)
    assert key[:25].max() == 0.0 and 0.2 < key.mean() < 0.6          # silent lead-in, then keying
    # where the key is down the 800 Hz bin stands out (the model's input, normalised)
    on, off = key > 0.9, key < 0.1
    assert feats[0, ::2][:401][on, 1].mean() > feats[0, ::2][:401][off, 1].mean() + 1.0
    # fading: unit mean power gain, so the linear mean of the instantaneous SNR is the scene's
    lin = []
    for i in range(40):
        st.channel = PRESETS["ccir_poor"]
        lin.append(np.mean(10 ** (sim_cpp.render(SceneConfig(target=st, receiver=rx), 100 + i)[4] / 10)))
    assert abs(10 * np.log10(np.mean(lin)) - 7.0) < 1.0
    _, _, _, key0, snr0 = sim_cpp.render(SceneConfig(target=None, receiver=rx), 2)
    assert key0.max() == 0.0 and np.all(np.isnan(snr0))


def test_ziggurat_normals():
    x = C.normals(2_000_000, 11).astype(np.float64)
    assert abs(x.mean()) < 0.003 and abs(x.var() - 1) < 0.005
    assert abs(np.mean(x ** 4) - 3.0) < 0.03                       # Gaussian kurtosis
    for k, p in ((1, 0.31731), (2, 0.04550), (3, 0.0026998), (4, 6.334e-5)):   # two-sided tails
        assert abs(np.mean(np.abs(x) > k) - p) < 4 * np.sqrt(p / x.size) + 1e-6, k


def test_sincos_fast_accuracy():
    x = np.linspace(-np.pi, np.pi, 200_001).astype(np.float32)
    sc = C.sincos_fast(x)
    assert np.max(np.abs(sc[:, 0] - np.sin(x.astype(np.float64)))) < 5e-7
    assert np.max(np.abs(sc[:, 1] - np.cos(x.astype(np.float64)))) < 5e-7


def test_pauses_option():
    from subnoise.sim.morse import estimate_duration
    s = KeyerStyle(wpm=20, jitter=0.0, speed_drift=0.0, pause_prob=0.3, pause_min_s=1.0, pause_max_s=6.0)
    text = "CQ CQ DE OK1IAK OK1IAK K"
    assert abs(C.estimate_duration(text, sim_cpp.style_dict(s)) - estimate_duration(text, s)) < 1e-9
    s0 = KeyerStyle(wpm=20, jitter=0.0, speed_drift=0.0)
    s1 = KeyerStyle(wpm=20, jitter=0.0, speed_drift=0.0, pause_prob=1.0, pause_min_s=2.0, pause_max_s=2.0)
    g0 = C.key_text(text, sim_cpp.style_dict(s0), 3200, 1, 0.1, 40.0)[1]
    g1 = C.key_text(text, sim_cpp.style_dict(s1), 3200, 1, 0.1, 40.0)[1]
    last = lambda g: np.flatnonzero(g)[-1] / 3200
    assert abs((last(g1) - last(g0)) - 2.0 * text.count(" ")) < 0.01      # every word gap + 2 s
    assert g0.sum() == g1.sum()                                          # the same marks


@pytest.mark.parametrize("p", [0.0, 0.5])
def test_pauses_share_in_sampler(p):
    from subnoise.sim.scene import random_scene_config
    rng = np.random.default_rng(4)
    py = np.mean([random_scene_config(rng, 1.0, p_pauses=p, p_empty=0.0).target.style.pause_prob > 0 for _ in range(2000)])
    assert abs(py - p) < 0.04


def test_broad_text_alphabet_and_default_unchanged():
    """The broad generator writes only the 42-character alphabet; p_broad = 0 draws nothing (default scenes)."""
    from subnoise import sim_cpp
    if not sim_cpp.available():
        pytest.skip("subnoise._csim not built")
    m = sim_cpp._csim
    ok = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,./? ")
    for s in range(3000):
        for short in (False, True):
            t = m.broad_message(s, short)
            assert t.strip() and set(t) <= ok, t
    a = sim_cpp.CppStream(seed=5, batch=4, threads=1)
    b = sim_cpp.CppStream(seed=5, batch=4, threads=1, p_broad=0.0)
    x, y = next(iter(a)), next(iter(b))
    assert all(bool((u == v).all()) or (u.isnan() & v.isnan()).all() for u, v in zip(x, y))


def test_noise_beds():
    """Recorded beds: p_bed = 0 (or no beds) leaves the stream unchanged; p_bed = 1 changes only the floor (the same
    labels and truth); render() with a bed of zeros keeps only the scene's signals."""
    import torch
    from subnoise import sim_cpp
    from subnoise.sim.channel import ChannelModel
    from subnoise.sim.scene import SceneConfig, Station
    if not sim_cpp.available():
        pytest.skip("subnoise._csim not built")
    rng = np.random.default_rng(0)
    beds = rng.standard_normal((5, 38400)).astype(np.float32) * 3

    def first(**kw):
        return next(iter(sim_cpp.CppStream(seed=9, batch=6, threads=2, **kw)))
    base, off, on = first(), first(beds=beds, p_bed=0.0), first(beds=beds, p_bed=1.0)
    assert all(bool((u == v).all()) or (u.isnan() & v.isnan()).all() for u, v in zip(base, off))
    assert not torch.equal(base[0], on[0])                                  # another floor
    for i in (1, 2, 3, 4):                                                  # targets, lengths, SNR, key truth
        assert bool((base[i] == on[i]).all()) or (base[i].isnan() & on[i].isnan()).all()
    with pytest.raises(Exception):
        sim_cpp.CppStream(seed=9, batch=2, threads=1, beds=beds[:, :100], p_bed=0.5)
    cfg = SceneConfig(target=Station(text="TEST", style=KeyerStyle(wpm=25, jitter=0.0), snr_db=10.0,
                                     channel=ChannelModel("static"), lead_s=0.5),
                      receiver=ReceiverConfig(filter_low_hz=50, filter_high_hz=1550, agc=False, clip_level=None,
                                              adc_bits=None))
    _, _, quiet, _, _ = sim_cpp.render(cfg, 3, keep_audio=True, bed=np.zeros(38400, np.float32))
    _, _, white, _, _ = sim_cpp.render(cfg, 3, keep_audio=True)
    f = np.fft.rfftfreq(quiet.shape[1], 1 / 3200)
    band = (f > 1000) & (f < 1500)
    q, w = (np.abs(np.fft.rfft(x[0])) ** 2 for x in (quiet, white))
    tone = (f > 790) & (f < 810)                           # (the receiver normalises the level: ratios only)
    assert q[band].sum() / q[tone].sum() < 1e-3 * w[band].sum() / w[tone].sum()   # no floor, sidebands only


def test_trunc_rule_labels_and_targets():
    """Scene trunc_rule (train.py --trunc-rule): characters with < 2 dits of silence to the window edge (or to a
    cut neighbour's visible end) are not labelled; the first / last word is truncated with < 5 dits. 20 WPM, no
    jitter: a dit is 60 ms. Without the rule the render is unchanged (5 values)."""
    from subnoise.sim.morse import KeyerStyle
    from subnoise.sim.scene import SceneConfig, Station
    dit = 1.2 / 20

    def run(text, lead, dur=12.0, rule=True):
        st = Station(text=text, style=KeyerStyle(wpm=20, jitter=0.0), snr_db=30.0, lead_s=lead, fit=False)
        d = sim_cpp.spec(SceneConfig(duration_s=dur, target=st), np.random.default_rng(0))
        if rule:
            d["trunc_rule"] = True
        out = sim_cpp._csim.render(d, 1)
        if not rule:
            return out
        first = lambda a: int(a[np.isfinite(a)][0]) if np.isfinite(a).any() else None   # noqa: E731
        return out[1], first(out[5]), first(out[6])

    t = "CQ DE OK1IAK"
    assert run(t, 1.0) == (t, 0, 0)
    assert run(t, 0.0) == ("Q DE OK1IAK", 1, 0)              # first mark at the edge: undecidable
    assert run(t, 1 * dit) == ("Q DE OK1IAK", 1, 0)
    assert run(t, 3 * dit) == (t, 1, 0)                       # a character space: kept, word maybe cut
    assert run(t, 6 * dit) == (t, 0, 0)
    assert run(t, -0.03) == ("Q DE OK1IAK", 1, 0)             # inside C's first dah
    assert run(t, -(34 - 2) * dit) == ("DE OK1IAK", 1, 0)    # 2 dits before DE: in the word gap
    lab, s, e = run("CQ CQ CQ DE OK1IAK OK1IAK K", 0.5, dur=4.0)
    assert (s, e) == (0, 1) and lab.startswith("CQ") and len(lab) < 12
    assert len(run(t, 1.0, rule=False)) == 5                 # the rule off: render as before


def test_prosign_symbols_labels_and_join_targets():
    """Prosign symbols ('+' <AR>, '=' <BT>, '*' <SK>, ...) are keyed run together, labelled as their letters, and
    with join_targets the junction inside them is 1, ordinary letter gaps 0, word gaps not targets."""
    from subnoise.sim.morse import KeyerStyle
    from subnoise.sim.scene import SceneConfig, Station

    def run(text):
        st = Station(text=text, style=KeyerStyle(wpm=20, jitter=0.0), snr_db=30.0, lead_s=1.0, fit=False)
        d = sim_cpp.spec(SceneConfig(duration_s=12.0, target=st), np.random.default_rng(0))
        d["join_targets"] = True
        out = sim_cpp._csim.render(d, 1)
        j = out[7]
        return out[1], j[np.isfinite(j)], out[3]

    lab, j, _ = run("W1AW = TEST +")
    assert lab == "W1AW BT TEST AR" and (j == 1).sum() == 4 and (j == 0).sum() > 10   # 2 frames per 1-dit junction
    assert run("A R")[1].size == 0                                               # a word gap: no target
    lab, j, _ = run("AR")
    assert lab == "AR" and set(j.tolist()) == {0.0}
    s = sim_cpp.CppStream(seed=4, batch=32, threads=2, feat_norm="running", p_prosign=1.0)
    b = next(iter(s))
    assert len(b) == 9 and int((b[8] == 1).sum()) > 0 and not torch_isfinite_any(b[6])


def torch_isfinite_any(x):
    import torch
    return bool(torch.isfinite(x).any())
