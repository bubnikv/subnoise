"""Per-over choice between our decoder and CWformer from their confidences (the single-band "max quality" tier).

Each over is decoded by both systems; e04 (or any third decoder) is a witness only. Features per over: for each of
the two, the mean and minimum per-character confidence and the share of characters under 0.6, the pairwise text
disagreements of the three (edit distance / length), and the length difference. A logistic model (fit on a
calibration set by scripts/ensemble_conf.py, saved as JSON) gives P(CWformer is better); the over takes CWformer's
text when it exceeds 0.5. On cw-morse1 padded test (report half): q7_m1b 4.46 %, CWformer 5.80 %, selector 3.45 %.

Our confidences: per printed character the max posterior over its CTC span (`char_confidences`); CWformer's:
its per-token softmax probability (subnoise.eval.external.CWformerWeb.decode_conf).
"""
from __future__ import annotations

import json

import numpy as np

N_FEATURES = 11


def _lev(a: str, b: str) -> int:
    from .eval.score import lev
    return lev(a, b)


def _norm(s: str) -> str:
    """As the off-air evaluation (scripts/eval_offair.py norm): prosign tags out, our alphabet only."""
    import re
    from .config import CHARS
    s = re.sub(r"<[^>]+>", " ", (s or "").upper())
    return " ".join("".join(ch for ch in s if ch in CHARS).split())


def _stats(c) -> list[float]:
    c = np.asarray(c, float) if len(c) else np.array([0.0])
    return [float(c.mean()), float(c.min()), float((c < 0.6).mean())]


def features(r_text: str, r_conf, c_text: str, c_conf, e_text: str) -> np.ndarray:
    """[N_FEATURES] for one over: ours (r), CWformer (c), witness (e); the last entry is the constant 1."""
    rt, ct, et = _norm(r_text), _norm(c_text), _norm(e_text)
    n = max(1, len(rt), len(ct))
    return np.array(_stats(r_conf) + _stats(c_conf) +
                    [_lev(rt, ct) / n, _lev(rt, et) / n, _lev(ct, et) / n, (len(rt) - len(ct)) / n, 1.0])


def char_confidences(lp: np.ndarray) -> tuple[str, list[float]]:
    """Greedy text of CTC log-probs [T, C] (no word-gap rule: spaces as the model emits them) and per printed
    character the max posterior over its span."""
    from .config import BLANK_INDEX, CHARS
    am = lp.argmax(-1)
    spans, prev = [], -1
    for f, c in enumerate(am):
        c = int(c)
        if c == BLANK_INDEX:
            prev = -1
            continue
        if c == prev:
            spans[-1][2] = f
            continue
        spans.append([c, f, f])
        prev = c
    text = " ".join("".join(CHARS[s[0]] for s in spans).split())
    conf = [float(np.exp(lp[s[1]:s[2] + 1, s[0]].max())) for s in spans if CHARS[s[0]] != " "]
    return text, conf


class Selector:
    def __init__(self, mu: np.ndarray, sd: np.ndarray, w: np.ndarray, cols: list[int] | None = None):
        self.cols = list(range(N_FEATURES)) if cols is None else list(cols)
        self.mu, self.sd, self.w = (np.asarray(v, float) for v in (mu, sd, w))

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, cols: list[int] | None = None, steps: int = 4000, lr: float = 0.3):
        """X [n, N_FEATURES], y [n] in {0, 0.5, 1} (1: CWformer better, 0.5: tie); cols: a feature subset that ends
        with the constant feature."""
        cols = list(range(X.shape[1])) if cols is None else list(cols)
        if cols[-1] != N_FEATURES - 1:
            raise ValueError("cols must end with the constant feature (index N_FEATURES - 1)")
        Xc = X[:, cols]
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
        Z = (Xc - mu) / sd
        Z[:, -1] = 1.0                          # the constant column (its last entry)
        w = np.zeros(Z.shape[1])
        for _ in range(steps):
            p = 1 / (1 + np.exp(-Z @ w))
            w -= lr * Z.T @ (p - y) / len(y)
        return cls(mu, sd, w, cols)

    def p_second(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)[:, self.cols]
        Z = (X - self.mu) / self.sd
        Z[:, -1] = 1.0
        return 1 / (1 + np.exp(-Z @ self.w))

    def choose(self, r_text: str, r_conf, c_text: str, c_conf, e_text: str) -> str:
        x = features(r_text, r_conf, c_text, c_conf, e_text)
        return c_text if self.p_second(x)[0] > 0.5 else r_text

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"cols": self.cols, "mu": self.mu.tolist(), "sd": self.sd.tolist(), "w": self.w.tolist()}, f)

    @classmethod
    def load(cls, path: str) -> "Selector":
        with open(path) as f:
            d = json.load(f)
        return cls(d["mu"], d["sd"], d["w"], d["cols"])
