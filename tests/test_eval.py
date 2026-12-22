import numpy as np

from subnoise.decode import edit_distance
from subnoise.eval.decoder import plan_windows, Stitch
from subnoise.eval.overs import Condition, render_over, snr500_amplitude, FS
from subnoise.eval.score import lev_free


def test_lev_free_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = "".join(rng.choice(list("AB C"), rng.integers(1, 8)))
        t = "".join(rng.choice(list("AB C"), rng.integers(0, 12)))
        brute = min(edit_distance(p, t[i:j]) if j > i else len(p)
                    for i in range(len(t) + 1) for j in range(i, len(t) + 1))
        assert lev_free(p, t) == brute, (p, t)


def test_snr500_calibration():
    c = Condition("t", "t", wpm=20, jitter=0.0)
    ov = render_over(c, 0)
    a = snr500_amplitude(10.0)
    key = np.abs(ov.signal) > 0  # key-down region (the edges are short)
    p_sig = np.mean((a * ov.signal[key]) ** 2)       # a^2 / 2 for a unit tone
    n0 = np.var(ov.noise) * 2 / FS                   # one-sided noise density
    assert abs(10 * np.log10(p_sig / (n0 * 500)) - 10.0) < 0.3


def test_windows_commit_every_frame_once():
    for n in (100, 401, 402, 1000, 3001):
        plan = plan_windows(n, Stitch(1, 2, 3), 3200 / 48)
        cover = np.zeros(n, int)
        for a, b, k0, k1 in plan:
            assert a <= k0 <= k1 <= b
            cover[k0:k1] += 1
        assert np.all(cover == 1), n


def test_fading_keeps_mean_power():
    c = Condition("t", "t", wpm=20, jitter=0.0, fade="itu:poor", tail_s=60)
    p = [np.mean(render_over(c, s).signal[: FS * 20] ** 2) for s in range(20)]
    flat = np.mean(render_over(Condition("t", "t", wpm=20, jitter=0.0, tail_s=60), 0).signal[: FS * 20] ** 2)
    assert 0.75 < np.mean(p) / flat < 1.25
