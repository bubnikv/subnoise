"""libdcwt's grammar beam (docs/GRAMMAR_BEAM.md): width 1 = the greedy decoder exactly, word classes, and a toy glued
call the grammar splits where the space is acoustically uncertain (and does not where it is not)."""
from __future__ import annotations

import numpy as np
import pytest

from subnoise.stream_text import CStreamText, CallMemory, Grammar

CHARS = ",./0123456789?ABCDEFGHIJKLMNOPQRSTUVWXYZ "
SPACE, BLANK = 40, 41


def _lib_has_beam():
    try:
        CStreamText()
        return hasattr(CStreamText._lib, "dcwt_set_beam")
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _lib_has_beam(), reason="libdcwt without the grammar beam (build.sh)")


def frames(spec):
    """spec: list of (class probabilities dict) per frame -> log-probs [T, 42] (the rest blank-ish floor)."""
    out = np.full((len(spec), 42), np.log(1e-6), np.float32)
    for t, d in enumerate(spec):
        rest = 1.0 - sum(d.values())
        for c, p in d.items():
            out[t, CHARS.index(c) if isinstance(c, str) else c] = np.log(p)
        out[t, BLANK] = np.log(max(rest, 1e-6)) if BLANK not in d else out[t, BLANK]
    return out - np.log(np.exp(out).sum(1, keepdims=True))


def word(w, gap=2):
    spec = []
    for ch in w:
        spec += [{ch: 0.95}, {ch: 0.95}] + [{BLANK: 0.97}] * gap
    return spec


def glued(space_p):
    """CQ, then one frame where the space has probability space_p (blank the rest), then OK1ABC."""
    return frames(word("CQ") + [{SPACE: space_p, BLANK: 1 - space_p}] + word("OK1ABC"))


def grammar(tmp_path, **kw):
    lines = ["lw 1", "delta 2", "prune 12", "bigram BOS NONWORD -4", "bigram PROC NONWORD -4", "bigram CALL NONWORD -4",
             "proc CQ", "proc TEST", "proc DE"] + [f"{k} {v}" for k, v in kw.items()]
    p = tmp_path / "g.txt"
    p.write_text("\n".join(lines) + "\n")
    return Grammar(p)


def decode(lp, **kw):
    s = CStreamText(**kw)
    return s.push(lp, np.zeros(len(lp), np.float32)) + s.flush()


def test_width1_and_no_grammar_equal_greedy():
    rng = np.random.default_rng(3)
    for _ in range(40):
        lp = rng.normal(0, 3, (300, 42)).astype(np.float32)
        lp[:, BLANK] += 4
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        key = rng.normal(0, 2, 300).astype(np.float32)
        for cfg in (dict(), dict(gap_rule="silence", silence_s=0.7, word_gate=0.5, word_gate_ctx_s=3.0,
                                 space_bias=-0.5, blank_bias=-1.0)):
            g = CStreamText(**cfg)
            a = g.push(lp, key) + g.flush()
            for w in (1, 8):
                b = CStreamText(beam=w, **cfg)
                assert b.push(lp, key) + b.flush() == a


def test_word_classes(tmp_path):
    g = grammar(tmp_path)
    assert g.word_class("OK1ABC") == "CALL"
    assert g.word_class("SV1/4L6MM") == "CALL"
    assert g.word_class("CQ") == "PROC"
    assert g.word_class("5NN") == "REPORT"
    assert g.word_class("14") == "NUM"
    for w in ("T12", "A223", "2N", "5T"):                 # cut numbers (T/O 0, A 1, N 9, E 5)
        assert g.word_class(w) == "NUM"
    assert g.word_class("TEE") == "NONWORD"
    for w in ("CQOK1ABC", "OK1ABCTEST", "UA0AXXTEST"):
        assert g.word_class(w) == "NONWORD"


def test_grammar_splits_an_uncertain_glued_call(tmp_path):
    g = grammar(tmp_path)
    lp = glued(0.3)                                   # greedy: blank wins the frame -> glued
    assert decode(lp) == "CQOK1ABC"
    assert decode(lp, beam=8, grammar=g) == "CQ OK1ABC"
    lp = glued(0.002)                                 # no acoustic room for a space: the grammar must not invent one
    assert decode(lp, beam=8, grammar=g) == "CQOK1ABC"


def test_memory_prior_is_capped(tmp_path):
    g = grammar(tmp_path, mu=5, delta=1, letters=1)   # letter mode (2b); a big memory bonus, capped at 1 nat
    m = CallMemory(8)
    m.add("OK1ABD")
    spec = word("OK1AB") + [{"C": 0.9, "D": 0.1}, {"C": 0.9, "D": 0.1}]   # D is 2.2 nats behind per frame, 2 frames
    lp = frames(spec + [{BLANK: 0.97}] * 3)
    assert decode(lp, beam=8, grammar=g, memory=m) == "OK1ABC"   # 4.4 nats of acoustics > the 1-nat cap


def test_boundary_mode_never_changes_letters(tmp_path):
    g = grammar(tmp_path)
    rng = np.random.default_rng(7)
    for _ in range(30):
        lp = rng.normal(0, 2.5, (400, 42)).astype(np.float32)
        lp[:, BLANK] += 3
        lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        a, b = decode(lp), decode(lp, beam=8, grammar=g)
        assert a.replace(" ", "") == b.replace(" ", "")
