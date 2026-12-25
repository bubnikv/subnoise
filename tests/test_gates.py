"""Stitcher confidence gates (char_gate, word_gate): off by default; drop unconfident characters / whole words."""
import numpy as np

from subnoise.config import BLANK_INDEX, CHARS, NUM_CLASSES
from subnoise.eval.stitch import PosteriorStitcher, StitchCfg


def _logits():
    """200 frames of confident blank; a confident T (frame 50) and an unconfident E (frame 56) in one word, and a
    lone unconfident I (frame 150) after a pause longer than the 2 s word gap."""
    x = np.full((200, NUM_CLASSES), -10.0, np.float32)
    x[:, BLANK_INDEX] = 10.0
    x[50] = -10.0
    x[50, CHARS.index("T")] = 10.0
    for f, ch in ((56, "E"), (150, "I")):
        x[f] = -10.0
        x[f, CHARS.index(ch)] = 1.0              # argmax, but its probability is about 0.33
        x[f, BLANK_INDEX] = 0.8
        x[f, CHARS.index("A")] = x[f, CHARS.index("N")] = 0.5
    return x


def _decode(**kw):
    st = PosteriorStitcher(StitchCfg(**kw))
    st.add_window(0, _logits(), True)
    st.take(True)
    return st.transcript


def test_gates_off_by_default():
    assert _decode() == "TE I"


def test_char_gate_drops_unconfident_characters():
    assert _decode(char_gate=0.5) == "T"


def test_word_gate_keeps_unconfident_characters_inside_a_confident_word():
    assert _decode(word_gate=0.5) == "TE"


def test_word_gate_context_keeps_a_weak_word_near_confident_text():
    # the lone I is 100 frames (3 s) after the confident T: kept with 4 s of context, dropped with 2 s
    assert _decode(word_gate=0.5, word_gate_ctx_s=4.0) == "TE I"
    assert _decode(word_gate=0.5, word_gate_ctx_s=2.0) == "TE"
