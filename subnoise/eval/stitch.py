"""e04's posterior stitcher (ref/deepcw-engine examples/python/decode_morse.py, PosteriorStitcher, MIT
License, Copyright (c) 2026 e04), as SDRIAK and ionospotter run it: windows every `step_s`, from
`left_context_s` before the frozen point to the live edge (at most `max_segment_s`); the log-probs of
overlapping windows averaged with smoothstep ramps (`left_ramp_s` from a window's start, `right_ramp_s`
to its end), characters dilated by +-1 frame, a blank run of >= 2.01 s read as a word gap, and only
characters that end before the frozen point (`freeze_guard_s` behind the window's end) committed.

The code follows upstream line for line; the constants are parameters (upstream: 12, 2, 1, 4, 2, 2, 1).
All times are in output frames of the model (hop 48 x stride 2 at 3200 Hz: 30 ms).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..config import BLANK_INDEX, CHARS, NUM_CLASSES

HOP_SAMPLES = 96                   # output frame = 48-sample hop x stride 2
SAMPLE_RATE = 3200
FPS = SAMPLE_RATE / HOP_SAMPLES    # 33.3 output frames a second
WORD_BOUNDARY_BLANK_HOPS = 134     # 2.01 s in input hops
DILATION_FRAMES = 1
MIN_VIEW_WEIGHT = 1e-3
UNCOVERED_LOG_PROB = -30.0
SPACE_INDEX = CHARS.index(" ")


# The deployed decode (30 Dec): silence word-gap rule 0.7 s + decode bias (space -0.5, blank -1) + word gate 0.5 with
# 3 s context. Clip stage: bias + gate -0.17 / -0.26 (trunc_join s1 / s2, test); contest replay (21 slices) bias + gate
# vs plain: 27 / 10 calls, p 0.008, false spots -5 %. Needs the key-state head (aux_heads models).
RELEASE = dict(gap_rule="silence", silence_s=0.7, space_bias=-0.5, blank_bias=-1.0, word_gate=0.5, word_gate_ctx_s=3.0)

@dataclass
class StitchCfg:
    """Defaults: the setting SDRIAK's baseline and ionospotter use (L 1, G 2, S 3, upstream ramps).
    Upstream's own defaults are left_s 4, guard_s 2, step_s 1."""
    left_s: float = 1.0
    guard_s: float = 2.0
    step_s: float = 3.0
    left_ramp_s: float = 2.0
    right_ramp_s: float = 1.0
    max_segment_s: float = 12.0
    min_pending_s: float = 2.0
    # A blank run this long between two characters becomes a word gap (upstream: 134 hops = 2.01 s).
    # It counts from one character's CTC spike, near its end, to the next one's, so a slow, long
    # character (a digit at 10-12 WPM: ~1.8 s) trips it: inf disables the rule.
    word_gap_s: float = 2.01
    # "blank": upstream's rule (blank frames spike to spike). "silence": a blank run becomes a word gap when it
    # holds >= silence_s of key-up by the model's key-state output (aux_heads models only), so a long slow
    # character (key-down) never trips it and a pause does at any speed.
    # silence_s 0.7 (30 Dec; was 1.2): a 10 WPM word gap (7 dits = 0.84 s) trips it, a 5 WPM letter gap (0.72 s) about
    # does not. 10 WPM bench floor (+20 dB) 2.01 s blank -> 0.7 s silence: t256s 5.7 -> 0.0 %, trunc_join 8.6 -> 2.5 %;
    # whole bench (trunc_join) fading_speed -1.08 dB, speed -0.21, others +-0.02; real clips -0.03..-0.05 (4 models, test
    # and validation). The comparison default stays "blank" (the registry's yardstick); RELEASE is the deployed decode.
    gap_rule: str = "blank"
    silence_s: float = 0.7
    # Key gate (aux_heads models; 0 = off): a character is dropped unless the averaged key-down probability reaches
    # key_gate somewhere in the key_gate_s before its CTC spike, so text the key-state output did not hear (noise)
    # is not printed.
    key_gate: float = 0.0
    key_gate_s: float = 0.5
    # Character gate (0 = off): a character is dropped unless its own averaged CTC posterior reaches char_gate on
    # some frame of its span (the spike's confidence).
    char_gate: float = 0.0
    # Word gate (0 = off): a word (characters between spaces in one take) is dropped unless at least one of its
    # characters reaches word_gate; uncertain characters inside a confident word are kept.
    word_gate: float = 0.0
    # Word gate context (s; 0 = off): an unconfident word is kept when a confident character lies within this time
    # before or after it (K, R, cut numbers and E E sit next to the rest of a transmission; false text in noise is
    # isolated).
    word_gate_ctx_s: float = 0.0
    # Decode-time calibration (0 = off): added to the averaged log-probabilities of the space class and of the blank
    # before the greedy read (> 0 space: more word spaces; < 0 blank: fewer dropped characters). The gates still read
    # the unbiased posteriors.
    space_bias: float = 0.0
    blank_bias: float = 0.0

    @classmethod
    def release(cls, **kw) -> "StitchCfg":
        """The deployed decode (models with the key-state head): RELEASE's settings, then kw."""
        return cls(**{**RELEASE, **kw})

    @property
    def needs_key(self) -> bool:
        return self.gap_rule == "silence" or self.key_gate > 0


@dataclass
class Span:
    char: str
    start_frame: int
    end_frame: int


def smoothstep(v):
    t = np.clip(v, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def log_softmax(x):
    peak = x.max(axis=-1, keepdims=True)
    return x - (peak + np.log(np.exp(x - peak).sum(axis=-1, keepdims=True)))


def dilated_log_probs(logits: np.ndarray) -> np.ndarray:
    lp = log_softmax(logits.astype(np.float32))
    r = DILATION_FRAMES
    padded = np.pad(lp, ((r, r), (0, 0)), constant_values=-np.inf)
    dil = np.max([padded[o:o + len(lp)] for o in range(2 * r + 1)], axis=0)
    dil[:, BLANK_INDEX] = lp[:, BLANK_INDEX]
    return log_softmax(dil)


def _longest_true_run(mask, carry):
    """Longest run of True in mask, the first run extended by `carry` frames if mask starts True."""
    best = cur = 0
    for i, v in enumerate(mask):
        cur = cur + 1 if v else 0
        best = max(best, cur + (carry if cur == i + 1 else 0))
    return best


def decode_ctc_greedy(scores, word_boundary_frames, previous_symbol, blank_frames, keyup=None, silence_frames=0,
                      silence_needed=None):
    """keyup (silence rule): per frame key-up (bool); a blank run between characters becomes a space when it
    holds >= silence_needed consecutive key-up frames (silence_frames carried from the previous take)."""
    argmax = scores.argmax(axis=-1)
    idx = argmax.copy()
    n = len(idx)
    previous = -2 if previous_symbol == "char" else SPACE_INDEX if previous_symbol == "space" else -1
    f = 0
    while f < n:
        if idx[f] != BLANK_INDEX:
            previous = int(idx[f])
            f += 1
            continue
        run_start = f
        while f < n and idx[f] == BLANK_INDEX:
            f += 1
        following = int(idx[f]) if f < n else -1
        if keyup is not None:
            run_length = _longest_true_run(keyup[run_start:f], silence_frames if run_start == 0 else 0)
            needed = silence_needed
        else:
            run_length = f - run_start + (blank_frames if run_start == 0 else 0)
            needed = word_boundary_frames
        if run_length >= needed and previous not in (-1, SPACE_INDEX) and following >= 0 \
                and following != SPACE_INDEX:
            idx[run_start:f] = SPACE_INDEX
    spans, prev, active = [], -1, None
    for f, i in enumerate(idx):
        i = int(i)
        if i == BLANK_INDEX:
            prev, active = -1, None
            continue
        if i == prev:
            if active is not None:
                active.end_frame = f
            continue
        prev = i
        if i >= len(CHARS):
            active = None
            continue
        active = Span(CHARS[i], f, f)
        spans.append(active)
    return spans, argmax


def lane_text(spans, prepend_space):
    out, lead, pending = [], prepend_space, False
    for s in spans:
        if s.char.isspace():
            if not out:
                lead = True
            else:
                pending = True
            continue
        if pending:
            out.append(" ")
            pending = False
        out.append(s.char)
    return "".join(out), lead


class PosteriorStitcher:
    def __init__(self, cfg: StitchCfg):
        self.cfg = cfg
        self.max_segment_samples = int(cfg.max_segment_s * SAMPLE_RATE)
        self.left_context_frames = round(cfg.left_s * FPS)
        self.freeze_guard_frames = round(cfg.guard_s * FPS)
        self.word_boundary_frames = (math.ceil(cfg.word_gap_s * SAMPLE_RATE / HOP_SAMPLES - 1e-9)
                                     if math.isfinite(cfg.word_gap_s) else 1 << 30)
        self.row_base = 0
        self.sums = np.zeros((0, NUM_CLASSES), np.float32)
        self.weights = np.zeros(0, np.float32)
        self.ksums = np.zeros(0, np.float32)        # weighted key-down probability (silence rule)
        self.silence = cfg.gap_rule == "silence"
        self.key_gate = cfg.key_gate
        self.bias = None
        if cfg.space_bias or cfg.blank_bias:
            self.bias = np.zeros(NUM_CLASSES, np.float32)
            self.bias[SPACE_INDEX], self.bias[BLANK_INDEX] = cfg.space_bias, cfg.blank_bias
        self.key_gate_frames = max(1, round(cfg.key_gate_s * FPS))
        self.char_gate = cfg.char_gate
        self.word_gate = cfg.word_gate
        self.word_gate_ctx = round(cfg.word_gate_ctx_s * FPS)
        self.last_confident_frame = -(1 << 30)
        self.silence_needed = max(1, round(cfg.silence_s * FPS))
        self.silence_frames = 0
        self.covered_end = self.frozen_end = self.committed_end = 0
        self.previous_symbol, self.blank_frames, self.has_committed_text = "none", 0, False
        self.transcript = ""

    @property
    def context_start_frame(self) -> int:
        return max(0, self.frozen_end - self.left_context_frames)

    def window_start_frame(self, end_sample: int) -> int:
        return max(self.context_start_frame, math.ceil((end_sample - self.max_segment_samples) / HOP_SAMPLES))

    def add_window(self, start_frame: int, logits: np.ndarray, is_final: bool, key: np.ndarray | None = None) -> None:
        n = len(logits)
        if n <= 0:
            if is_final:
                self.frozen_end = self.covered_end
            return
        end_frame = start_frame + n
        self._ensure_rows(end_frame)
        lp = dilated_log_probs(logits)
        frames = np.arange(max(0, self.frozen_end - start_frame), n)
        left = np.inf if start_frame == 0 else frames / FPS
        right = np.inf if is_final else (n - 1 - frames) / FPS
        w = np.maximum(MIN_VIEW_WEIGHT, smoothstep(left / self.cfg.left_ramp_s) *
                       smoothstep(right / self.cfg.right_ramp_s)).astype(np.float32)
        w = np.broadcast_to(w, frames.shape)
        rows = start_frame + frames - self.row_base
        self.sums[rows] += w[:, None] * lp[frames]
        self.weights[rows] += w
        if key is not None:
            self.ksums[rows] += w * key[frames]
        self.covered_end = max(self.covered_end, end_frame)
        self.frozen_end = self.covered_end if is_final else max(self.frozen_end, end_frame - self.freeze_guard_frames)

    def take(self, final: bool = False) -> str:
        """Commit what is settled; returns the text to append to the transcript (with its leading space)."""
        start = self.committed_end
        if self.covered_end - start <= 0:
            return ""
        starts_word = not self.has_committed_text or self.previous_symbol == "space"
        scores = self._read_scores(start, self.covered_end)
        keyup = self._read_keyup(start, self.covered_end) if self.silence else None
        read = scores if self.bias is None else scores + self.bias
        spans, argmax = decode_ctc_greedy(read, self.word_boundary_frames, self.previous_symbol, self.blank_frames,
                                          keyup, self.silence_frames, self.silence_needed)
        for s in spans:
            s.start_frame += start
            s.end_frame += start
        if self.key_gate > 0:
            kd = self._read_keydown(start, self.covered_end)
            spans = [s for s in spans if s.char.isspace() or
                     kd[max(0, s.end_frame - start - self.key_gate_frames):s.end_frame - start + 1].max(initial=0)
                     >= self.key_gate]
        if self.char_gate > 0:
            lg = np.log(self.char_gate)
            spans = [s for s in spans if s.char.isspace() or
                     scores[s.start_frame - start:s.end_frame - start + 1, CHARS.index(s.char)].max() >= lg]
        if self.word_gate > 0:
            lg, keep, word = np.log(self.word_gate), [], []
            conf = [s.end_frame for s in spans if not s.char.isspace() and
                    scores[s.start_frame - start:s.end_frame - start + 1, CHARS.index(s.char)].max() >= lg]
            near = ([self.last_confident_frame] + conf) if self.word_gate_ctx > 0 else []

            def flush():
                if not word:
                    return
                ok = max(scores[s.start_frame - start:s.end_frame - start + 1, CHARS.index(s.char)].max()
                         for s in word) >= lg
                if not ok and near:
                    a, b = word[0].start_frame - self.word_gate_ctx, word[-1].end_frame + self.word_gate_ctx
                    ok = any(a <= f <= b for f in near)
                if ok:
                    keep.extend(word)
            for s in spans:
                if s.char.isspace():
                    flush()
                    word = []
                    keep.append(s)
                else:
                    word.append(s)
            flush()
            spans = keep
        limit = math.inf if final else self.frozen_end
        count = 0
        for i, s in enumerate(spans):
            if s.end_frame + 1 >= limit:
                break
            if not s.char.isspace():
                count = i + 1
        out = ""
        if count > 0 and self.word_gate > 0:
            lg = np.log(self.word_gate)
            for s in spans[:count]:
                if not s.char.isspace() and \
                        scores[s.start_frame - start:s.end_frame - start + 1, CHARS.index(s.char)].max() >= lg:
                    self.last_confident_frame = max(self.last_confident_frame, s.end_frame)
        if count > 0:
            text, lead = lane_text(spans[:count], starts_word)
            if text:
                out = (" " if lead and self.transcript else "") + text
                self.transcript += out
            self.has_committed_text = True
            self.committed_end = spans[count - 1].end_frame + 1
            self.previous_symbol, self.blank_frames = "char", 0
        remaining = spans[count:]
        nxt = next((s for s in remaining if not s.char.isspace()), None)
        release_end = min(self.covered_end if final else self.frozen_end,
                          nxt.start_frame if nxt else math.inf) - 1
        prev_sym, blanks, sil = self.previous_symbol, self.blank_frames, self.silence_frames
        if count > 0:
            sil = 0
        f = self.committed_end
        while f < release_end:
            if argmax[f - start] == SPACE_INDEX:
                prev_sym, blanks = "space", 0
            else:
                blanks += 1
            if keyup is not None:
                sil = sil + 1 if keyup[f - start] else 0
            f += 1
        if release_end > self.committed_end:
            self.previous_symbol, self.blank_frames, self.silence_frames = prev_sym, blanks, sil
            self.committed_end = int(release_end)
        elif count > 0:
            self.silence_frames = 0
        self._drop_rows_before(self.committed_end)
        return out

    def _ensure_rows(self, end_frame):
        missing = end_frame - self.row_base - len(self.weights)
        if missing > 0:
            self.sums = np.concatenate([self.sums, np.zeros((missing, NUM_CLASSES), np.float32)])
            self.weights = np.concatenate([self.weights, np.zeros(missing, np.float32)])
            self.ksums = np.concatenate([self.ksums, np.zeros(missing, np.float32)])

    def _drop_rows_before(self, frame):
        d = min(frame - self.row_base, len(self.weights))
        if d > 0:
            self.sums, self.weights, self.ksums = self.sums[d:], self.weights[d:], self.ksums[d:]
            self.row_base += d

    def _read_scores(self, start, end):
        rows = slice(start - self.row_base, end - self.row_base)
        w = self.weights[rows]
        scores = np.full((end - start, NUM_CLASSES), UNCOVERED_LOG_PROB, np.float32)
        scores[:, BLANK_INDEX] = 0.0
        cov = w > 0
        scores[cov] = self.sums[rows][cov] / w[cov, None]
        return scores

    def _read_keydown(self, start, end):
        """Per frame: the averaged key-down probability (uncovered frames: 0)."""
        rows = slice(start - self.row_base, end - self.row_base)
        w = self.weights[rows]
        k = np.zeros(end - start, np.float32)
        cov = w > 0
        k[cov] = self.ksums[rows][cov] / w[cov]
        return k

    def _read_keyup(self, start, end):
        """Per frame: the averaged key-down probability below 0.5 (uncovered frames: key-up)."""
        return self._read_keydown(start, end) < 0.5


class StreamState:
    """One over decoded as upstream's main loop does: a window every step from min_pending_s on, then
    finalize() windows until the end is covered."""

    def __init__(self, n_samples: int, cfg: StitchCfg):
        self.n = n_samples
        self.st = PosteriorStitcher(cfg)
        self.step = int(cfg.step_s * SAMPLE_RATE)
        self.end_sample = int(cfg.min_pending_s * SAMPLE_RATE)
        self.final_phase = self.end_sample >= n_samples
        self.done = False

    def next_window(self) -> tuple[int, int, bool]:
        """-> (start output frame, end sample, is_final)"""
        if not self.final_phase:
            return self.st.window_start_frame(self.end_sample), self.end_sample, False
        start = self.st.context_start_frame
        end = min(self.n, start * HOP_SAMPLES + self.st.max_segment_samples)
        return start, end, end >= self.n

    def feed(self, start_frame: int, logits: np.ndarray, is_final: bool, key: np.ndarray | None = None) -> None:
        self.st.add_window(start_frame, logits, is_final, key)
        self.st.take(is_final)
        if self.final_phase:
            self.done = is_final
        else:
            self.end_sample += self.step
            if self.end_sample >= self.n:
                self.final_phase = True
