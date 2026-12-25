"""CTC prefix beam search over our 42 classes, with an optional character n-gram "structure grammar".

The grammar is trained on the training simulator's own text generator (subnoise.sim.text.random_message): calls
drawn evenly over the valid call structure, exchanges, procedure, words and groups. It therefore knows the shape of
amateur traffic but prefers no particular callsign (docs/DECODING_POLICY.md: the structure prior "(a)"). Score of a
prefix: log P_ctc + lm_weight * log P_lm + length_bonus * characters.

    lm = CharNGram.train(order=5, messages=200_000)
    text = beam_search(log_probs, beam=16, lm=lm, lm_weight=0.3, length_bonus=0.5)
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .config import BLANK_INDEX, CHARS

NEG = -1e30


def _lse(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


class CharNGram:
    """Interpolated absolute-discount character n-gram (Kneser-Ney-like without continuation counts), over CHARS
    with ^ as the start symbol and $ as the end. log_prob(history, char) in nats."""

    def __init__(self, order: int, counts: dict, discount: float = 0.75):
        self.order, self.d = order, discount
        self.counts = counts                       # history string -> {char: count}
        self.totals = {h: sum(c.values()) for h, c in counts.items()}
        self.types = {h: len(c) for h, c in counts.items()}
        self.vocab = CHARS + ["$"]
        self.cache: dict = {}

    @classmethod
    def train(cls, order: int = 5, messages: int = 200_000, seed: int = 0, texts=None,
              fragments: bool = False) -> "CharNGram":
        """fragments: train on random pieces of messages (a clip or a window starts and ends anywhere in a
        transmission), so the start / end symbols do not pull decodes toward whole messages."""
        from .sim.text import random_message
        rng = np.random.default_rng(seed)
        counts: dict = defaultdict(lambda: defaultdict(int))
        src = texts if texts is not None else (random_message(rng) for _ in range(messages))
        ok = set(CHARS)
        for t in src:
            t = " ".join("".join(c for c in t.upper() if c in ok).split())
            if fragments and len(t) > 4:
                i0 = int(rng.integers(0, len(t) - 2))
                t = t[i0:i0 + int(rng.integers(2, max(3, len(t) - i0) + 1))].strip()
            s = "^" * (order - 1) + t + "$"
            for i in range(order - 1, len(s)):
                for k in range(order):
                    counts[s[i - k:i]][s[i]] += 1
        return cls(order, {h: dict(c) for h, c in counts.items()})

    def log_prob(self, history: str, ch: str) -> float:
        h = ("^" * (self.order - 1) + history)[-(self.order - 1):] if self.order > 1 else ""
        key = (h, ch)
        if key in self.cache:
            return self.cache[key]
        p = 1.0 / len(self.vocab)
        for k in range(0, self.order):              # from unigram up to the full history
            hk = h[len(h) - k:] if k else ""
            c = self.counts.get(hk)
            if not c:
                continue
            tot, typ = self.totals[hk], self.types[hk]
            p = max(c.get(ch, 0) - self.d, 0.0) / tot + self.d * typ / tot * p
        v = math.log(max(p, 1e-12))
        if len(self.cache) < 2_000_000:
            self.cache[key] = v
        return v


def greedy(log_probs: np.ndarray) -> str:
    am = log_probs.argmax(-1)
    out, prev = [], -1
    for t in am:
        if t != prev and t != BLANK_INDEX:
            out.append(CHARS[t])
        prev = t
    return " ".join("".join(out).split())


def beam_search(log_probs: np.ndarray, beam: int = 16, lm: CharNGram | None = None, lm_weight: float = 0.3,
                length_bonus: float = 0.0, prune: float = -8.0) -> str:
    """log_probs [T, 42] (natural log, blank = BLANK_INDEX). Prefix beam search; characters whose frame log-prob
    is below `prune` (and below the frame's best) are not extended. Spaces collapse as in greedy decoding."""
    space = CHARS.index(" ")
    beams = {(): (0.0, NEG, 0.0)}                  # prefix -> (log p_blank, log p_nonblank, lm score)
    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        cand = np.flatnonzero((lp >= prune) | (lp >= lp.max()))
        nb: dict = defaultdict(lambda: [NEG, NEG, 0.0])
        for prefix, (pb, pnb, lms) in beams.items():
            tot = _lse(pb, pnb)
            e = nb[prefix]                          # stay: blank, or repeat of the last character
            e[0] = _lse(e[0], tot + lp[BLANK_INDEX])
            e[2] = lms
            if prefix:
                e[1] = _lse(e[1], pnb + lp[prefix[-1]])
            for c in cand:
                if c == BLANK_INDEX:
                    continue
                if c == space and (not prefix or prefix[-1] == space):
                    continue
                new = prefix + (int(c),)
                add = (pb if prefix and c == prefix[-1] else tot) + lp[c]
                ne = nb[new]
                if ne[0] <= NEG and ne[1] <= NEG:
                    ne[2] = lms + (lm_weight * lm.log_prob("".join(CHARS[i] for i in prefix), CHARS[c])
                                   if lm is not None else 0.0) + length_bonus
                ne[1] = _lse(ne[1], add)
        beams = dict(sorted(nb.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2], reverse=True)[:beam])
    best = max(beams.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2]
               + (lm_weight * lm.log_prob("".join(CHARS[i] for i in kv[0]), "$") if lm is not None else 0.0))
    return " ".join("".join(CHARS[i] for i in best[0]).split())
