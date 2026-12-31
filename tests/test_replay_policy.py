"""The skimmer replay's call finding on hand-built inputs with known answers: call extraction (spots_of), time-resolved
reads (policy_timed.spots_timed), the spot policy on synthetic records (synth_band.policy_keys, current and timed),
detector v2 on toy spectrograms (a weak line, plain noise, a broadband crash), and the repeat combiner's segmenting
and word-bounded contains scoring (scripts/combine.py)."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

sr = importlib.import_module("skimmer_replay")
pt = importlib.import_module("policy_timed")
sb = importlib.import_module("synth_band")
cb = importlib.import_module("combine")


# ---- spots_of / spots_timed ----

def test_spots_of_tokens_and_despace():
    calls = [c for c, _, _ in sr.spots_of("CQ TEST OK1ABC 5NN 12", 14050e3, 0.0)]
    assert calls == ["OK1ABC"]
    calls = [c for c, _, _ in sr.spots_of("CQ O K 1 A B C TEST", 14050e3, 0.0)]
    assert "OK1ABC" in calls
    assert sr.spots_of("CQ TEST 5NN TU", 14050e3, 0.0) == []


def test_spots_timed_dates_reads_inside_the_transmission():
    text = "CQ TEST OK1ABC " + "5NN 12 TU " * 8 + "CQ TEST OK1ABC"
    sp = pt.spots_timed(text, 14050e3, 1000.0, 1100.0)
    assert [c for c, _, _ in sp] == ["OK1ABC", "OK1ABC"]
    t1, t2 = sp[0][2], sp[1][2]
    assert 1000.0 <= t1 < 1020.0 < 1080.0 < t2 <= 1100.0
    # current point: both reads at the transmission's start
    assert {t for _, _, t in sr.spots_of(text, 14050e3, 1000.0)} == {1000.0}


# ---- the spot policy (synth_band.policy_keys = spot_policy.Prepared's rule) ----

def rec(t0, t1, khz, text, model="m"):
    return {"t0": t0, "t1": t1, "khz": khz, "hyp": {model: text}}


def keys(recs, timed=False):
    return {c for c, _ in sb.policy_keys(recs, "m", timed=timed)}


def test_policy_needs_two_transmissions():
    one = [rec(0, 10, 14050.0, "CQ TEST OK1ABC")]
    assert keys(one) == set()
    two = one + [rec(30, 40, 14050.2, "TU OK1ABC TEST")]
    assert keys(two) == {"OK1ABC"}
    # the second read 1.5 kHz away is another line: no spot
    far = one + [rec(30, 40, 14051.5, "TU OK1ABC TEST")]
    assert keys(far) == set()


def test_policy_timed_counts_reads_in_one_long_transmission():
    run = [rec(0, 120, 14050.0, "CQ TEST OK1ABC " + "5NN 12 TU " * 10 + "OK1ABC TEST")]
    assert keys(run) == set()                  # current: one transmission, one bucket
    assert keys(run, timed=True) == {"OK1ABC"}


def test_policy_rival_more_read_wins():
    recs = [rec(0, 10, 14050.0, "CQ OK1ABC"), rec(30, 40, 14050.0, "CQ OK1ABC"), rec(60, 70, 14050.0, "CQ OK1ABC"),
            rec(90, 100, 14050.0, "CQ OK1ABG"), rec(120, 130, 14050.0, "CQ OK1ABG")]
    assert keys(recs) == {"OK1ABC"}            # OK1ABG: one edit away, read less


# ---- detector v2 ----

RATE = 96000.0
FPS = RATE / sr.HOP                            # 50 frames a second


def noise_spec(seconds=20, seed=1):
    rng = np.random.default_rng(seed)
    return rng.exponential(1.0, (int(seconds * FPS), sr.NFFT)).astype(np.float32)


def test_v2_finds_a_weak_line_v1_misses():
    P = noise_spec(seconds=40)
    j = sr.NFFT // 2 + 80                      # +2000 Hz
    P[500:900, j] *= 2.0                       # +3 dB for 8 s of 40: under v1's 12 dB frame rule
    v2 = sr.find_transmissions_v2(P, RATE)
    assert len(v2) == 1
    t0, t1, f = v2[0]
    assert 9.0 <= t0 <= 11.0 and 17.0 <= t1 <= 19.0 and f == pytest.approx(2000.0)
    assert sr.find_transmissions(P, RATE) == []


def test_v2_quiet_on_noise_and_on_a_broadband_crash():
    P = noise_spec(seed=2)
    assert sr.find_transmissions_v2(P, RATE) == []
    P[300:340] *= 1000.0                       # lightning: every bin of 0.8 s, 30 dB up
    P[600:640] *= 1000.0
    P[900:940] *= 1000.0
    assert sr.find_transmissions_v2(P, RATE) == []


# ---- repeat combiner: segments and word-bounded contains ----

def peaky(text, frames_per=4, gap=2):
    """[T, 42] log-probs that spell text (space = class 40, blank = 41), 0.999 on the chosen class."""
    from subnoise.config import CHAR_TO_INDEX
    seq = []
    for ch in text:
        seq += [CHAR_TO_INDEX[ch]] * frames_per + [cb.BLANK] * gap
    p = np.full((len(seq), 42), 0.001 / 41)
    p[np.arange(len(seq)), seq] = 0.999
    return np.log(p)


def test_segments_cut_at_long_blanks():
    lp = np.concatenate([peaky("CQ"), np.log(np.full((80, 42), 1e-4)), peaky("TU")])
    lp[len(peaky("CQ")):len(peaky("CQ")) + 80, cb.BLANK] = np.log(1 - 41e-4)
    segs = cb.segments(lp)
    assert len(segs) == 2
    assert segs[0][1] <= segs[1][0]


def test_word_bounded_contains_gives_fragments_no_credit():
    lp = peaky("CQ UA9DD K")
    loose = cb.contains_logp(cb.fold(lp), ["UA9DD", "A9DD"])
    assert np.exp(loose).min() > 0.9           # contains-scoring credits the fragment as much as the call
    tight = cb.contains_logp(cb.bound(lp), [" UA9DD ", " A9DD "])
    assert np.exp(tight[0]) > 0.9 and np.exp(tight[1]) < 1e-3
