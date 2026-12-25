"""CTC prefix beam search and the structure grammar (subnoise.decode_beam)."""
import numpy as np

from subnoise.config import BLANK_INDEX, CHARS
from subnoise.decode_beam import CharNGram, beam_search, greedy


def _peaky(seq, ambiguous=None):
    T = len(seq) * 4
    lp = np.full((T, len(CHARS) + 1), -12.0)
    lp[:, BLANK_INDEX] = -0.01
    for i, ch in enumerate(seq):
        lp[i * 4 + 1] = -12.0
        lp[i * 4 + 1, CHARS.index(ch)] = -0.05
    if ambiguous:
        i, (a, pa), (b, pb) = ambiguous
        lp[i * 4 + 1, CHARS.index(a)], lp[i * 4 + 1, CHARS.index(b)] = pa, pb
    return lp


def test_beam_equals_greedy_on_clear_input():
    lp = _peaky("CQ DE OK1IAK")
    assert greedy(lp) == beam_search(lp) == "CQ DE OK1IAK"


def test_repeated_letters_need_a_blank():
    lp = _peaky("EE")
    assert beam_search(lp) == "EE"


def test_grammar_resolves_an_ambiguous_letter():
    lm = CharNGram.train(order=5, messages=20_000)
    lp = _peaky("CQ TEST", ambiguous=(5, ("S", -0.9), ("I", -0.6)))
    assert greedy(lp) == "CQ TEIT"
    assert beam_search(lp, lm=lm, lm_weight=0.5) == "CQ TEST"
