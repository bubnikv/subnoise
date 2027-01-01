"""Stream-native text decoding of a streaming model's output: the reference for engine/kernel/stream/dcwt.c.

The live decoder for a stream-ready model (IonoSpotter's job): frames arrive once, in order, each with 42 CTC
log-probabilities and a key-down logit (libdcws's output); text leaves with a bounded delay. Same rules as the
evaluation's stitcher decoding (subnoise.eval.stitch.PosteriorStitcher on one window), without its windows:
- dilation: each character class takes the max of its log-prob over frames t-1..t+1 (blank: its own), then
  log-softmax (DILATION_FRAMES = 1; stream edges padded with -inf, never chunk edges);
- greedy CTC: argmax per frame, runs of a symbol merged, blank separates; the model's own space class separates words;
- word gap: a blank run between two characters becomes a space when (gap rule "blank") it lasts >= word_gap_s, or
  (rule "silence") it holds >= silence_s of consecutive key-up frames (key-down probability < 0.5);
- word gate (0 = off): a word is printed when one of its characters reaches word_gate (its max dilated posterior over
  its span), or (word_gate_ctx_s > 0) a confident character of any word ends within word_gate_ctx_s of the word's
  span; a word is decided once the stream has passed its end + the context (or at flush).
- calibration (space_bias / blank_bias, 0 = off; StitchCfg's): added to the space / blank posteriors for the argmax
  only; the confidences (the word gate, the events) stay unbiased.
Characters leave when their span closes (no gate) or when their word is decided (gate). The key and character
gates
of the stitcher are not implemented (unused by the M1 settings).

Auxiliary heads (push(..., aux): per frame the logits of the word-completeness and run-together heads, libdcws's
dcws_push_multi_aux: truncated start, truncated end, run together; docs/DECODER_OUTPUT_CONTRACT.md): characters
then leave with their word (at its close; with the gate when it is decided). Inside a word, characters whose
junction reads run together (mean probability > 0.5 over the junction's frames) print as one tag, <AR>; the
stream's first word gets a leading '~' when the truncated-start probability over its frames (from the stream's
start to its end) is > 0.5, and a word still open at the flush a trailing '~' by the truncated-end head over its
frames (to the stream's end). Without aux the text is exactly as before.

Word events (take_events(): the words decided since the last call, docs/DECODER_OUTPUT_CONTRACT.md section 4):
with the word path on (a word gate or aux), one dict per decided word, printed or not: text (characters, prosign
tags, no '~'), first_frame / last_frame (output frames of its first / last character), conf_mean / conf_min (its
characters' max dilated posteriors), truncated_start / truncated_end (aux: the stream's first / an open last word
read truncated; else False), joins (indices of the characters run together with the previous one), printed (the
gate let it through). Over breaks follow from consecutive events' frames.
"""
from __future__ import annotations

import math

import numpy as np

from .config import BLANK_INDEX, CHARS, NUM_CLASSES, SPACE_INDEX

FPS = 3200 / 96
MAX_WORD = 64           # longer "words" are decided early (no space inserted)


class StreamText:
    def __init__(self, gap_rule: str = "blank", word_gap_s: float = 2.01, silence_s: float = 0.7,
                 word_gate: float = 0.0, word_gate_ctx_s: float = 0.0, space_bias: float = 0.0,
                 blank_bias: float = 0.0):
        self.silence = gap_rule == "silence"
        self.bias = None                 # calibration of the argmax only (StitchCfg space_bias / blank_bias)
        if space_bias or blank_bias:
            self.bias = np.zeros(NUM_CLASSES)
            self.bias[SPACE_INDEX], self.bias[BLANK_INDEX] = space_bias, blank_bias
        self.gap_frames = math.ceil(word_gap_s * FPS - 1e-9) if math.isfinite(word_gap_s) else 1 << 30
        self.sil_frames = max(1, round(silence_s * FPS))
        self.lg = math.log(word_gate) if word_gate > 0 else None
        self.ctx = round(word_gate_ctx_s * FPS) if word_gate_ctx_s > 0 else 0
        self.t = 0                       # frames received
        self.prev_lp = None              # raw log-probs of frame t-2 and t-1 (dilation window)
        self.cur_lp = None
        self.cur_k = 0.0
        self.sym = -1                    # current run's symbol (-1: none yet)
        self.span = None                 # open character span [cls, start, end, conf]
        self.last = "none"               # previous symbol class: none / char / space
        self.blank_run = 0
        self.keyup_run = 0
        self.keyup_best = 0
        self.word = []                   # characters of the open word: [cls, start, end, conf]
        self.pending = []                # closed words awaiting the gate decision: (spans, end frame)
        self.conf_ends = []              # end frames of confident characters (recent)
        self.last_conf = -(1 << 30)
        self.out_any = False
        self.space_due = False
        self.buf = []
        self.aux = None                  # per received frame (truncated start, truncated end, run together) probabilities
        self.first_done = False          # the stream's first word decided
        self.events = []                 # word events since the last take_events()

    # --- frames ------------------------------------------------------------------------------------------------
    def push(self, logp: np.ndarray, key_logit: np.ndarray, aux: np.ndarray | None = None) -> str:
        if aux is not None:
            p = 1.0 / (1.0 + np.exp(-np.asarray(aux, np.float64).reshape(len(key_logit), 3)))
            if self.aux is None:
                if self.t or self.cur_lp is not None:
                    raise ValueError("aux from the stream's first push on, or never")
                self.aux = []
            self.aux.extend(p.tolist())
        elif self.aux is not None:
            raise ValueError("aux missing: this stream was started with aux")
        for lp, k in zip(np.asarray(logp, np.float32), np.asarray(key_logit, np.float32)):
            if self.cur_lp is not None:
                self._frame(self.prev_lp, self.cur_lp, lp, self.cur_k)
                self._decide(self.t - 1, False)
            self.prev_lp, self.cur_lp, self.cur_k = self.cur_lp, lp, float(k)
        return self._take()

    def flush(self) -> str:
        if self.cur_lp is not None:
            self._frame(self.prev_lp, self.cur_lp, None, self.cur_k)
            self.cur_lp = None
        self.prev_lp = None
        self._close_span()
        open_at_flush = bool(self.word)
        self._close_word()
        if open_at_flush and self.aux is not None and self.pending:
            self.pending[-1] = self.pending[-1][:2] + (True,)     # the last word: no word gap after it
        self._decide(1 << 60, True)
        return self._take()

    def _take(self) -> str:
        s, self.buf = "".join(self.buf), []
        return s

    def _frame(self, a, b, c, k):
        """Frame self.t (raw log-probs b, neighbours a / c or None at the stream edges)."""
        d = b.astype(np.float64).copy()
        for n in (a, c):
            if n is not None:
                np.maximum(d, n, out=d)
        d[BLANK_INDEX] = b[BLANK_INDEX]
        m = d.max()
        d = d - (m + math.log(np.exp(d - m).sum()))
        s = int(d.argmax() if self.bias is None else (d + self.bias).argmax())     # d (confidences) unbiased
        t = self.t
        self.t += 1
        keyup = k < 0.0                                         # key-down probability sigmoid(k) < 0.5
        if s == BLANK_INDEX:
            self._close_span()
            self.sym = -1
            self.blank_run += 1
            self.keyup_run = self.keyup_run + 1 if keyup else 0
            self.keyup_best = max(self.keyup_best, self.keyup_run)
            return
        if s == self.sym and self.span is not None:           # the run goes on
            self.span[2] = t
            self.span[3] = max(self.span[3], float(d[s]))
            self._reset_gap()
            return
        self._close_span()
        if s == SPACE_INDEX:                                    # the model's own space
            if self.sym != SPACE_INDEX:
                self._close_word()
                self.last = "space"
            self.sym = s
            self._reset_gap()
            return
        # a new character: does the blank run before it make a word gap?
        if self.last == "char" and self.sym == -1:
            gap = self.keyup_best >= self.sil_frames if self.silence else self.blank_run >= self.gap_frames
            if gap:
                self._close_word()
        self.sym = s
        self.span = [s, t, t, float(d[s])]
        self.last = "char"
        self._reset_gap()

    def _reset_gap(self):
        self.blank_run = self.keyup_run = self.keyup_best = 0

    def _close_span(self):
        if self.span is None:
            return
        sp, self.span = self.span, None
        if self.lg is not None and sp[3] >= self.lg:
            self.conf_ends.append(sp[2])
            self.last_conf = max(self.last_conf, sp[2])
        if self.lg is None and self.aux is None:               # no gate: the character leaves now
            if self.space_due and self.out_any:
                self.buf.append(" ")
            self.buf.append(CHARS[sp[0]])
            self.out_any, self.space_due = True, False
            return
        self.word.append(sp)
        if len(self.word) >= MAX_WORD:
            self.pending.append((self.word, False))
            self.word = []

    def _close_word(self):
        """The open word ends at a word boundary (a space follows it)."""
        if self.lg is None and self.aux is None:
            self.space_due = self.space_due or self.out_any
            return
        if self.word:
            self.pending.append((self.word, True))
            self.word = []
        elif self.pending and self.pending[-1][1] is False:
            self.pending[-1] = (self.pending[-1][0], True)

    # --- output ------------------------------------------------------------------------------------------------
    def _word_parts(self, w, first: bool, last: bool):
        """A decided word: (text with run-together tags, joined character indices, truncated start, truncated end)."""
        if self.aux is None:
            return "".join(CHARS[s[0]] for s in w), [], False, False
        a = self.aux
        mean = lambda i0, i1, j: sum(a[f][j] for f in range(i0, i1 + 1)) / (i1 - i0 + 1)   # noqa: E731
        parts, run, joins = [], [CHARS[w[0][0]]], []
        for q, (prev, cur) in enumerate(zip(w, w[1:]), 1):
            g0, g1 = prev[2] + 1, cur[1] - 1                  # the junction: blank frames between the two spans
            if g1 < g0:
                g0, g1 = prev[2], cur[1]
            if mean(g0, g1, 2) > 0.5:
                run.append(CHARS[cur[0]])
                joins.append(q)
            else:
                parts.append(run)
                run = [CHARS[cur[0]]]
        parts.append(run)
        txt = "".join(("<" + "".join(r) + ">") if len(r) > 1 else r[0] for r in parts)
        ts = bool(first and mean(0, w[-1][2], 0) > 0.5)
        te = bool(last and mean(w[0][1], len(a) - 1, 1) > 0.5)
        return txt, joins, ts, te

    def take_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev

    def _decide(self, now, final):
        out = self.buf
        while self.pending:
            w, spaced = self.pending[0][:2]
            last = len(self.pending[0]) > 2 and self.pending[0][2]
            end = w[-1][2]
            if self.lg is not None and not final and now <= end + self.ctx:
                break
            self.pending.pop(0)
            printed = self.lg is None or max(s[3] for s in w) >= self.lg or bool(
                self.ctx and any(w[0][1] - self.ctx <= f <= end + self.ctx for f in self.conf_ends))
            txt, joins, ts, te = self._word_parts(w, not self.first_done, last)
            if printed:
                if self.space_due and self.out_any:
                    out.append(" ")
                out.append(("~" if ts else "") + txt + ("~" if te else ""))
                self.out_any = True
                self.space_due = False
            conf = [math.exp(s[3]) for s in w]
            self.events.append(dict(text=txt, first_frame=w[0][1], last_frame=end, conf_mean=sum(conf) / len(conf),
                                    conf_min=min(conf), truncated_start=ts, truncated_end=te, joins=joins,
                                    printed=printed))
            self.first_done = True
            if spaced:
                self.space_due = True
        if self.lg is not None and self.conf_ends:       # keep only what a later decision can still use
            first = self.pending[0][0][0][1] if self.pending else (
                self.word[0][1] if self.word else self.span[1] if self.span is not None else now)
            self.conf_ends = [f for f in self.conf_ends if f >= first - self.ctx]


def _event_type():
    import ctypes

    class DcwtEvent(ctypes.Structure):
        _fields_ = [("first_frame", ctypes.c_long), ("last_frame", ctypes.c_long), ("conf_mean", ctypes.c_float),
                    ("conf_min", ctypes.c_float), ("truncated_start", ctypes.c_int), ("truncated_end", ctypes.c_int),
                    ("printed", ctypes.c_int), ("njoins", ctypes.c_int), ("joins", ctypes.c_int * MAX_WORD),
                    ("text", ctypes.c_char * (3 * MAX_WORD + 1))]
    return DcwtEvent


class CStreamText:
    """libdcwt (engine/kernel/stream/dcwt.c, built by engine/kernel/stream/build.sh): the same decoder in C."""
    _lib = None
    _ev = None

    def __init__(self, gap_rule: str = "blank", word_gap_s: float = 2.01, silence_s: float = 0.7,
                 word_gate: float = 0.0, word_gate_ctx_s: float = 0.0, space_bias: float = 0.0,
                 blank_bias: float = 0.0, beam: int = 0, beam_delay_s: float = 2.0, grammar=None, memory=None):
        """beam > 0: the grammar beam (dcwt_set_beam; docs/GRAMMAR_BEAM.md) of that width, delay bound beam_delay_s;
        grammar: a Grammar (or None: acoustics only); memory: a CallMemory shared by a track's streams (or None)."""
        import ctypes
        import os
        from pathlib import Path
        if CStreamText._lib is None:
            lib = ctypes.CDLL(os.environ.get("SUBNOISE_LIBDCWT")
                              or str(Path(__file__).resolve().parents[1] / "engine/kernel/build/libdcwt.so"))
            lib.dcwt_open.restype = ctypes.c_void_p
            lib.dcwt_open.argtypes = [ctypes.c_int] + [ctypes.c_double] * 4
            lib.dcwt_push.restype = ctypes.c_long
            lib.dcwt_push.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
            lib.dcwt_push_aux.restype = ctypes.c_long
            lib.dcwt_push_aux.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_long]
            lib.dcwt_flush.restype = ctypes.c_long
            lib.dcwt_flush.argtypes = [ctypes.c_void_p]
            lib.dcwt_text.restype = ctypes.c_char_p
            lib.dcwt_text.argtypes = [ctypes.c_void_p]
            lib.dcwt_close.argtypes = [ctypes.c_void_p]
            if hasattr(lib, "dcwt_set_bias"):
                lib.dcwt_set_bias.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
            if hasattr(lib, "dcwt_set_beam"):
                lib.dcwt_set_beam.restype = ctypes.c_int
                lib.dcwt_set_beam.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
                                              ctypes.c_void_p]
                lib.dcwg_load.restype = ctypes.c_void_p
                lib.dcwg_load.argtypes = [ctypes.c_char_p]
                lib.dcwg_free.argtypes = [ctypes.c_void_p]
                lib.dcwg_class.restype = ctypes.c_int
                lib.dcwg_class.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                lib.dcwm_new.restype = ctypes.c_void_p
                lib.dcwm_new.argtypes = [ctypes.c_int]
                lib.dcwm_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                lib.dcwm_free.argtypes = [ctypes.c_void_p]
            CStreamText._ev = _event_type()
            lib.dcwt_events.restype = ctypes.POINTER(CStreamText._ev)
            lib.dcwt_events.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
            lib.dcwt_event_size.restype = ctypes.c_long
            if lib.dcwt_event_size() != ctypes.sizeof(CStreamText._ev):
                raise RuntimeError("libdcwt's event layout differs from the binding's")
            CStreamText._lib = lib
        self.s = self._lib.dcwt_open(1 if gap_rule == "silence" else 0, word_gap_s, silence_s, word_gate,
                                     word_gate_ctx_s)
        if not self.s:
            raise MemoryError("dcwt_open")
        if space_bias or blank_bias:
            if not hasattr(self._lib, "dcwt_set_bias"):
                raise RuntimeError("libdcwt predates dcwt_set_bias: rebuild (engine/kernel/stream/build.sh)")
            self._lib.dcwt_set_bias(self.s, space_bias, blank_bias)
        if beam:
            if not hasattr(self._lib, "dcwt_set_beam"):
                raise RuntimeError("libdcwt predates the grammar beam: rebuild (engine/kernel/stream/build.sh)")
            self._grammar, self._memory = grammar, memory          # kept alive as long as the stream
            if self._lib.dcwt_set_beam(self.s, int(beam), float(beam_delay_s), grammar.h if grammar else None,
                                       memory.h if memory else None):
                raise ValueError("dcwt_set_beam: width 1..64")
        self.events = []

    def _text(self, n: int) -> str:
        import ctypes
        if n < 0:
            raise MemoryError("dcwt")
        k = ctypes.c_long()
        ev = self._lib.dcwt_events(self.s, ctypes.byref(k))
        for i in range(k.value):
            e = ev[i]
            self.events.append(dict(text=e.text.decode(), first_frame=e.first_frame, last_frame=e.last_frame,
                                    conf_mean=e.conf_mean, conf_min=e.conf_min,
                                    truncated_start=bool(e.truncated_start), truncated_end=bool(e.truncated_end),
                                    joins=list(e.joins[:e.njoins]), printed=bool(e.printed)))
        return self._lib.dcwt_text(self.s).decode() if n else ""

    def take_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev

    def push(self, logp: np.ndarray, key_logit: np.ndarray, aux: np.ndarray | None = None) -> str:
        lp = np.ascontiguousarray(logp, np.float32)
        k = np.ascontiguousarray(key_logit, np.float32)
        if lp.ndim != 2 or lp.shape[1] != NUM_CLASSES or len(k) != len(lp):
            raise ValueError("logp [n, 42] and key_logit [n]")
        if aux is None:
            return self._text(self._lib.dcwt_push(self.s, lp.ctypes.data, k.ctypes.data, len(lp)))
        a = np.ascontiguousarray(aux, np.float32).reshape(len(lp), 3)
        return self._text(self._lib.dcwt_push_aux(self.s, lp.ctypes.data, k.ctypes.data, a.ctypes.data, len(lp)))

    def flush(self) -> str:
        return self._text(self._lib.dcwt_flush(self.s))

    def __del__(self):
        if getattr(self, "s", None) and self._lib is not None:
            self._lib.dcwt_close(self.s)
            self.s = None


def decode(logp: np.ndarray, key_logit: np.ndarray, chunk: int = 0, c: bool = False, **kw) -> str:
    """Whole stream at once (chunk = 0) or in pushes of `chunk` frames: the same text either way. c: libdcwt."""
    st = CStreamText(**kw) if c else StreamText(**kw)
    if chunk <= 0:
        return st.push(logp, key_logit) + st.flush()
    out = [st.push(logp[a:a + chunk], key_logit[a:a + chunk]) for a in range(0, len(logp), chunk)]
    return "".join(out) + st.flush()


assert NUM_CLASSES == 42 and BLANK_INDEX == 41


class Grammar:
    """A grammar table for the beam (libdcwt dcwg_load; format in engine/kernel/stream/dcwt.c)."""
    CLASSES = ("BOS", "PROC", "REPORT", "NUM", "CALL", "WORD", "NONWORD")

    def __init__(self, path):
        CStreamText()                                  # loads the library
        self._lib = CStreamText._lib
        self.h = self._lib.dcwg_load(str(path).encode())
        if not self.h:
            raise OSError(f"dcwg_load {path}")

    def word_class(self, w: str) -> str:
        return self.CLASSES[self._lib.dcwg_class(self.h, w.encode())]

    def __del__(self):
        if getattr(self, "h", None):
            self._lib.dcwg_free(self.h)
            self.h = None


class CallMemory:
    """The last `cap` calls read on one frequency track (libdcwt dcwm); its streams share it."""

    def __init__(self, cap: int = 64):
        CStreamText()
        self._lib = CStreamText._lib
        self.h = self._lib.dcwm_new(int(cap))
        if not self.h:
            raise MemoryError("dcwm_new")

    def add(self, call: str):
        self._lib.dcwm_add(self.h, call.encode())

    def __del__(self):
        if getattr(self, "h", None):
            self._lib.dcwm_free(self.h)
            self.h = None
