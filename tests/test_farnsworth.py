"""Farnsworth keying: whole transmission or whole words (never switched inside a word); sampler option off by default."""
import numpy as np
import pytest

from subnoise.sim.morse import KeyerStyle, _intervals
from subnoise.sim.scene import random_scene_config


def _gaps_by_word(text, style, seed=0):
    """Key-up intervals between the characters of each word (jitter-free style), per word."""
    iv = _intervals(text, style, np.random.default_rng(seed))
    words, cur, prev_char, gap = [], [], None, 0.0
    for mark, dur, ci in iv:
        if mark:
            if prev_char is not None and ci != prev_char:
                if text[prev_char + 1:ci].count(" "):        # a word gap: start a new word
                    words.append(cur)
                    cur = []
                else:
                    cur.append(gap)
            prev_char, gap = ci, 0.0
        else:
            gap += dur
    words.append(cur)
    return words


def _style(**kw):
    return KeyerStyle(wpm=20.0, keyer="paddle", jitter=0.0, speed_drift=0.0, on_off_imbalance=0.0, **kw)


def test_whole_transmission_stretches_every_character_gap():
    normal = _gaps_by_word("CQ TEST OK1IAK", _style())
    fw = _gaps_by_word("CQ TEST OK1IAK", _style(farnsworth_wpm=8.0))
    for n, f in zip(normal, fw):
        assert all(b > 2.0 * a for a, b in zip(n, f))


def test_per_word_farnsworth_never_switches_inside_a_word():
    text = " ".join(["PARIS", "OK1IAK", "TEST", "W1AW", "73", "QTH", "PRAGUE"] * 6)
    s = _style(farnsworth_wpm=8.0, farnsworth_word_prob=0.5)
    words = _gaps_by_word(text, s, seed=3)
    kinds = []
    for gaps in words:
        if not gaps:
            continue
        assert max(gaps) - min(gaps) < 1e-6, "a word mixes normal and Farnsworth character gaps"
        kinds.append(gaps[0] > 0.2)                          # stretched gaps are much longer than 3 dits (0.18 s)
    assert any(kinds) and not all(kinds)                     # some words Farnsworth, some normal


def test_sampler_option_off_by_default():
    a = random_scene_config(np.random.default_rng(5))
    b = random_scene_config(np.random.default_rng(5), p_farnsworth=0.0)
    assert a == b
    assert a.target is None or not a.target.style.farnsworth_wpm


def test_sampler_option_draws_farnsworth_targets():
    n = 0
    for seed in range(40):
        t = random_scene_config(np.random.default_rng(seed), p_farnsworth=1.0, p_empty=0.0).target
        st = t.style
        assert 15.0 <= st.wpm <= 25.0 and 5.0 <= st.farnsworth_wpm <= st.wpm - 3.0
        assert st.farnsworth_word_prob == 1.0 or 0.2 <= st.farnsworth_word_prob <= 0.6
        n += st.farnsworth_word_prob < 1.0
    assert 0 < n < 40


def test_cpp_stream_renders_farnsworth_scenes():
    sim_cpp = pytest.importorskip("subnoise.sim_cpp")
    if not sim_cpp.available():
        pytest.skip("csim not built")
    base = next(iter(sim_cpp.CppStream(seed=4, batch=64, threads=2, p_empty=0.0)))
    fw = next(iter(sim_cpp.CppStream(seed=4, batch=64, threads=2, p_empty=0.0, p_farnsworth=1.0)))
    assert fw[2].min() >= 1                                  # every target labelled
    assert fw[4].mean() < base[4].mean()                     # stretched gaps: less key-down time per window
