"""Stream-native text decoding: the Python reference equals the evaluation's stitcher on one window, libdcwt equals
the reference, and pushes of any size give the same text."""
import numpy as np
import pytest

from subnoise.config import BLANK_INDEX, NUM_CLASSES, SPACE_INDEX
from subnoise.eval.stitch import PosteriorStitcher, StitchCfg
from subnoise.stream_text import decode

SETTINGS = [{}, dict(word_gate=0.5, word_gate_ctx_s=3.0), dict(gap_rule="silence", word_gate=0.5, word_gate_ctx_s=3.0),
            dict(gap_rule="silence", silence_s=0.25, word_gate=0.97, word_gate_ctx_s=0.5),
            dict(word_gap_s=0.3, word_gate=0.97), dict(word_gap_s=float("inf")),
            dict(space_bias=-0.5, blank_bias=-2.0), dict(space_bias=-0.5, blank_bias=-1.0, word_gate=0.5, word_gate_ctx_s=3.0),
            dict(gap_rule="silence", space_bias=0.5, blank_bias=-1.0, word_gate=0.5, word_gate_ctx_s=3.0)]


def fake_stream(seed, n=1500):
    """CTC-like posteriors: blank most of the time, character runs of 1-4 frames of varying confidence, spaces now
    and then, key-down logits loosely following the characters; long noise stretches."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1, (n, NUM_CLASSES))
    logits[:, BLANK_INDEX] += 6
    key = rng.normal(-2, 1.5, n)
    t = 0
    while t < n:
        t += int(rng.integers(1, 60))
        if t >= n:
            break
        c = SPACE_INDEX if rng.random() < 0.08 else int(rng.integers(0, 40))
        ln = int(rng.integers(1, 5))
        logits[t:t + ln, c] += rng.uniform(3, 12)
        key[max(0, t - 8):t + ln] += rng.uniform(1, 5)
        t += ln
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    return lp.astype(np.float32), key.astype(np.float32)


@pytest.mark.parametrize("kw", SETTINGS)
def test_reference_equals_stitcher(kw):
    for seed in range(6):
        lp, kl = fake_stream(seed)
        st = PosteriorStitcher(StitchCfg(**kw))
        st.add_window(0, lp, True, 1 / (1 + np.exp(-kl)))
        st.take(True)
        assert decode(lp, kl, **kw) == st.transcript


@pytest.mark.parametrize("kw", SETTINGS)
def test_c_equals_reference_any_chunking(kw):
    pytest.importorskip("ctypes")
    for seed in range(12):
        lp, kl = fake_stream(100 + seed, 3000)
        ref = decode(lp, kl, **kw)
        for chunk in (0, 1, 7, 64):
            assert decode(lp, kl, chunk=chunk, **kw) == ref
            assert decode(lp, kl, chunk=chunk, c=True, **kw) == ref


def test_rounding_and_reuse_after_flush():
    """Half-frame settings round as Python (half to even); a state pushed after flush starts a new stream."""
    from subnoise.stream_text import CStreamText, StreamText
    for kw in (dict(gap_rule="silence", silence_s=0.075, word_gate=0.97, word_gate_ctx_s=0.375),
               dict(gap_rule="silence", silence_s=0.375)):
        for seed in range(4):
            lp, kl = fake_stream(300 + seed, 2000)
            assert decode(lp, kl, c=True, **kw) == decode(lp, kl, **kw)
    lp, kl = fake_stream(7, 1200)
    for cls in (StreamText, CStreamText):
        st = cls(word_gate=0.5, word_gate_ctx_s=1.0)
        first = st.push(lp[:600], kl[:600]) + st.flush()
        second = st.push(lp[600:], kl[600:]) + st.flush()
        assert first == decode(lp[:600], kl[:600], word_gate=0.5, word_gate_ctx_s=1.0)
        assert second.strip() == decode(lp[600:], kl[600:], word_gate=0.5, word_gate_ctx_s=1.0).strip()


def _frames(seq):
    """seq of (symbol or None for blank, frames) -> log-probs [T, 42] (one class at ~1), key logits [T]."""
    from subnoise.config import BLANK_INDEX, CHARS
    rows = []
    for sym, n in seq:
        c = BLANK_INDEX if sym is None else CHARS.index(sym)
        for _ in range(n):
            r = np.full(42, -12.0, np.float32)
            r[c] = -1e-4
            rows.append(r)
    lp = np.stack(rows)
    return lp, np.where(lp.argmax(1) == BLANK_INDEX, -3.0, 3.0).astype(np.float32)


def _aux(T, join=(), trunc_s=-5.0, trunc_e=-5.0):
    """Aux logits [T, 3]: truncated start / end everywhere, run together +5 on the given frame ranges."""
    a = np.full((T, 3), -5.0, np.float32)
    a[:, 0], a[:, 1] = trunc_s, trunc_e
    for i0, i1 in join:
        a[i0:i1, 2] = 5.0
    return a


@pytest.mark.parametrize("impl", ["py", "c"])
def test_aux_heads_tags_and_truncation_marks(impl):
    from subnoise.stream_text import CStreamText, StreamText
    if impl == "c":
        StreamText = CStreamText      # noqa: N806
    seq = [(None, 30), ("C", 3), (None, 3), ("Q", 3), (None, 80), ("A", 3), (None, 2), ("R", 3), (None, 2),
           ("K", 3), (None, 30)]
    lp, k = _frames(seq)
    T = len(lp)
    st = StreamText(word_gap_s=1.0)
    assert st.push(lp, k) + st.flush() == "CQ ARK"                            # no aux: as before
    j0 = 30 + 3 + 3 + 3 + 80 + 3                                              # the A-R junction's blank frames
    for kw, want in ((dict(), "CQ ARK"), (dict(join=[(j0, j0 + 2)]), "CQ <AR>K"),
                     (dict(join=[(j0, j0 + 2), (j0 + 5, j0 + 7)]), "CQ <ARK>"),
                     (dict(trunc_s=5.0), "~CQ ARK"), (dict(trunc_e=5.0), "CQ ARK~")):   # ARK still open at the flush
                                                                                # (0.9 s of blanks < the word gap)
        st = StreamText(word_gap_s=1.0)
        got = st.push(lp, k, _aux(T, **kw)) + st.flush()
        assert got == want, (kw, got)
    lp2, k2 = _frames(seq[:-1])                                               # the stream ends inside ARK's word
    st = StreamText(word_gap_s=1.0)
    assert st.push(lp2, k2, _aux(len(lp2), trunc_e=5.0)) + st.flush() == "CQ ARK~"
    st = StreamText(word_gap_s=1.0)                                           # chunked pushes: the same text
    a = _aux(T, join=[(j0, j0 + 2)], trunc_s=5.0)
    out = "".join(st.push(lp[i:i + 7], k[i:i + 7], a[i:i + 7]) for i in range(0, T, 7)) + st.flush()
    assert out == "~CQ <AR>K"


@pytest.mark.parametrize("gate", [0.0, 0.6])
def test_aux_c_matches_reference_random(gate):
    """Random streams (characters, blanks, spaces, junctions of varying length) with random smooth aux logits:
    libdcwt's text equals the reference's, whole and in chunked pushes, gated and not."""
    from subnoise.config import CHARS
    from subnoise.stream_text import CStreamText, StreamText
    rng = np.random.default_rng(7)
    letters = [c for c in CHARS if c != " "]
    for trial in range(40):
        seq = [(None, int(rng.integers(0, 40)))]
        for _ in range(int(rng.integers(1, 14))):
            seq.append((str(rng.choice(letters)), int(rng.integers(1, 5))))
            r = rng.random()
            seq.append((None, int(rng.integers(1, 4)) if r < 0.6 else int(rng.integers(20, 90))))
            if r > 0.9:
                seq.append((" ", 2))
        lp, k = _frames([s for s in seq if s[1] > 0])
        lp = lp + rng.normal(0, 0.3, lp.shape).astype(np.float32)       # some confidence variation
        T = len(lp)
        aux = np.cumsum(rng.normal(0, 1.2, (T, 3)), 0).astype(np.float32) / 3.0
        kw = dict(word_gap_s=1.0, word_gate=gate, word_gate_ctx_s=1.0 if gate else 0.0)
        outs, evs = [], []
        for impl in (StreamText, CStreamText):
            st = impl(**kw)
            outs.append(st.push(lp, k, aux) + st.flush())
            evs.append(st.take_events())
            st = impl(**kw)
            ch = int(rng.integers(1, 30))
            outs.append("".join(st.push(lp[i:i + ch], k[i:i + ch], aux[i:i + ch]) for i in range(0, T, ch)) + st.flush())
        assert len(set(outs)) == 1, (trial, outs)
        assert len(evs[0]) == len(evs[1]) and len(evs[0]) > 0, trial      # word events: the same, field by field
        for a, b in zip(*evs):
            for f in ("text", "first_frame", "last_frame", "truncated_start", "truncated_end", "joins", "printed"):
                assert a[f] == b[f], (trial, f, a, b)
            assert abs(a["conf_mean"] - b["conf_mean"]) < 1e-5 and abs(a["conf_min"] - b["conf_min"]) < 1e-5
        printed = " ".join(("~" if e["truncated_start"] else "") + e["text"] + ("~" if e["truncated_end"] else "")
                           for e in evs[0] if e["printed"])
        assert printed == outs[0], (trial, printed, outs[0])          # events carry exactly the printed text
