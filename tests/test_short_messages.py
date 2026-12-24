"""--short-prob: one short transmission placed anywhere in the clip, noise around it (C++ and Python)."""
import numpy as np

from subnoise import _csim
from subnoise.config import CHAR_TO_INDEX
from subnoise.sim.scene import random_scene_config
from subnoise.sim.text import contest_text, short_message
from subnoise.sim_cpp import CppStream

IDX = {v: k for k, v in CHAR_TO_INDEX.items()}


def test_short_message_texts():
    for seed in range(200):
        for s in (_csim.short_message(seed), short_message(np.random.default_rng(seed))):
            assert 1 <= len(s.split()) <= 12 and len(s) <= 100, s      # up to 3 pieces of <= 4 words
    assert len(contest_text(np.random.default_rng(0)).split()) >= 10      # contest_text unchanged in kind


def test_python_scene_places_short_message():
    leads = []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        cfg = random_scene_config(rng, p_short=1.0, p_empty=0.0)
        t = cfg.target
        assert t is not None and len(t.text) <= 100
        leads.append(t.lead_s)
    assert max(leads) > 6.0 and min(leads) < 1.0                          # anywhere in the 12 s clip


def test_cpp_stream_short_labels_and_noise_after():
    def batch(p_short):
        st = CppStream(seed=3, batch=64, threads=2, p_empty=0.0, p_short=p_short)
        f, t, n, s, k, si = next(iter(st))
        return n.numpy(), k.numpy()

    n_short, key_short = batch(1.0)
    n_base, key_base = batch(0.0)
    assert np.median(n_short) < np.median(n_base)

    def silent(k, a, b):   # share of clips with no key-down in output frames [a, b)
        return ((np.nan_to_num(k[:, a:b]) > 0.5).mean(axis=1) == 0).mean()

    T = key_short.shape[1]
    # the base text starts within 2 s and often runs to the end; a short message leaves noise on both sides
    assert silent(key_short, 0, T // 6) > 0.25 > 0.05 > silent(key_base, 0, T // 6)
    assert silent(key_short, T - T // 4, T) > 0.5 > silent(key_base, T - T // 4, T)
