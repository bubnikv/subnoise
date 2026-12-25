"""Coherent CW tracker: a Rao-Blackwellised particle filter (mixture Kalman filter) over keying and channel.

Model, per step of `dt` seconds on the complex baseband of one line (z_t = block mean of the IQ around the line):
- keying: a semi-Markov on/off process; each particle carries its key state and how long it has lasted
  (switching hazard 0 below a minimum duration, then dt / mean duration);
- channel: the complex gain h is AR(1) with memory rho = exp(-pi * doppler * dt) (flat fading: for a CW tone
  the Watterson paths merge into one gain), times a residual rotation exp(2 pi i f dt) (f pre-estimated);
- coherence breaks: at a key-down after a gap of g seconds the carrier phase resets with probability
  p_reset(g) (semi-break-in returning to RX, a PLL / DDS retune); measured on OK1HRA's IQ
  (scripts/phase_coherence.py): continues ~0.70 after element gaps, ~0.53 after letter gaps, ~0 after word gaps;
- observation: z = k h + n, n ~ CN(0, sigma2).
Given a particle's key path, h is linear-Gaussian: each particle runs an exact scalar complex Kalman filter
(mean m, variance P), a reset sets (m, P) = (0, q). Weights by the Kalman predictive likelihood; systematic
resampling when the effective sample size falls under half.
Variants for headroom checks: doppler = inf (rho = 0: no channel memory, the non-coherent detector with the same
keying prior), and reset_all (a reset at every key-down: coherence within marks only).
Output: the filtered key-down probability per step and the particles' mean channel estimate.
"""
from __future__ import annotations

import numpy as np


def p_continue(gap_s: np.ndarray) -> np.ndarray:
    """Probability that the carrier phase continues across a key-up gap (OK1HRA measurement, null-corrected)."""
    return np.where(gap_s < 0.15, 0.70, np.where(gap_s < 0.40, 0.53, 0.0))


class CoherentTracker:
    def __init__(self, dt: float = 0.005, n: int = 400, doppler: float = 0.3, mark_s=(0.02, 0.10),
                 space_s=(0.02, 0.18), reset_all: bool = False, seed: int = 0):
        self.dt, self.n, self.reset_all = dt, n, reset_all
        self.rho = 0.0 if not np.isfinite(doppler) else float(np.exp(-np.pi * doppler * dt))
        self.min_on, self.min_off = int(round(mark_s[0] / dt)), int(round(space_s[0] / dt))
        self.haz_on, self.haz_off = dt / mark_s[1], dt / space_s[1]
        self.rng = np.random.default_rng(seed)

    def run(self, z: np.ndarray, sigma2: float, q: float, f_res: float = 0.0):
        """z [T] complex baseband per step -> (p_key [T] filtered key-down probability, h_mean [T])."""
        n, rng = self.n, self.rng
        k = np.zeros(n, bool)
        d = np.full(n, 1000)                        # steps in the current state
        m = np.zeros(n, complex)
        P = np.full(n, q)
        logw = np.zeros(n)
        rot = np.exp(2j * np.pi * f_res * self.dt)
        rho2 = self.rho ** 2
        pk = np.empty(len(z))
        hm = np.empty(len(z), complex)
        for t, zt in enumerate(z):
            # keying transition
            haz = np.where(k, np.where(d >= self.min_on, self.haz_on, 0.0), np.where(d >= self.min_off, self.haz_off, 0.0))
            flip = rng.random(n) < haz
            down = flip & ~k                         # key-down after a gap of d steps
            gap = d * self.dt
            k = k ^ flip
            d = np.where(flip, 1, d + 1)
            # channel prediction, coherence breaks at key-down
            m = self.rho * rot * m
            P = rho2 * P + (1 - rho2) * q
            reset = down & ((rng.random(n) >= p_continue(gap)) | self.reset_all)
            m = np.where(reset, 0.0, m)
            P = np.where(reset, q, P)
            # update and weights: key down: z ~ CN(m, P + sigma2); key up: z ~ CN(0, sigma2)
            S = np.where(k, P + sigma2, sigma2)
            mu = np.where(k, m, 0.0)
            logw += -np.abs(zt - mu) ** 2 / S - np.log(S)
            K = np.where(k, P / (P + sigma2), 0.0)
            m = m + K * (zt - m)
            P = (1 - K) * P
            w = np.exp(logw - logw.max())
            w /= w.sum()
            pk[t] = w[k].sum()
            hm[t] = (w * m).sum()
            if 1.0 / (w ** 2).sum() < n / 2:      # systematic resampling
                idx = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n), n - 1)
                k, d, m, P = k[idx], d[idx], m[idx], P[idx]
                logw = np.zeros(n)
        return pk, hm


def blocks(y: np.ndarray, fs: float, dt: float) -> np.ndarray:
    """Complex baseband at fs -> block means of dt seconds."""
    s = int(round(fs * dt))
    n = len(y) // s
    return y[:n * s].reshape(n, s).mean(1)


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    """Area under the ROC curve of score for the boolean truth (rank formulation)."""
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    pos = truth.sum()
    neg = len(truth) - pos
    return float((r[truth].sum() - pos * (pos + 1) / 2) / max(1, pos * neg))
