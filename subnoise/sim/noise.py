"""Noise and interference: AWGN, QRN (static crashes), man-made impulse noise, QRM sources.

All generators return real-valued audio [n_ant, n] at sample rate fs.  Amplitudes are
relative to unit-variance AWGN unless noted.
"""
from __future__ import annotations

import numpy as np


def awgn(n_ant: int, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((n_ant, n)).astype(np.float32)


def _decaying_burst(length: int, fs: float, tau_s: float, rng) -> np.ndarray:
    t = np.arange(length) / fs
    return (rng.standard_normal(length) * np.exp(-t / tau_s)).astype(np.float32)


def qrn_crashes(n_ant: int, n: int, fs: float, rng: np.random.Generator, rate_hz: float = 1.0,
                level_db: float = 20.0, correlation: float = 0.9) -> np.ndarray:
    """Lightning static: Poisson clusters of decaying impulses with heavy-tailed amplitudes.
    The same crash hits all antennas (sferic is far away) with partially random gains."""
    out = np.zeros((n_ant, n), np.float32)
    n_crash = rng.poisson(rate_hz * n / fs)
    for _ in range(n_crash):
        start = int(rng.integers(0, n))
        dur = int(fs * float(np.exp(rng.uniform(np.log(0.003), np.log(0.4)))))
        amp = 10 ** (level_db / 20) * float(rng.pareto(2.5) + 0.3)
        # Cluster of sub-strokes
        burst = np.zeros(dur, np.float32)
        for _ in range(int(rng.integers(1, 8))):
            s = int(rng.integers(0, max(dur, 1)))
            ln = max(dur - s, 1)
            burst[s:] += _decaying_burst(ln, fs, float(rng.uniform(0.0005, 0.02)), rng) * float(rng.pareto(2.0) + 0.2)
        end = min(n, start + dur)
        for a in range(n_ant):
            g = amp * (correlation + (1 - correlation) * float(rng.rayleigh(0.8)))
            out[a, start:end] += g * burst[: end - start]
    return out


def crackle(n_ant: int, n: int, rng: np.random.Generator, prob: float = 1e-3, level_db: float = 15.0) -> np.ndarray:
    """Middleton class-A-like Bernoulli-Gaussian impulsive background (distant QRN, arcing)."""
    hits = rng.random((n_ant, n)) < prob
    return (hits * rng.standard_normal((n_ant, n)) * 10 ** (level_db / 20)).astype(np.float32)


def powerline_noise(n_ant: int, n: int, fs: float, rng: np.random.Generator, line_hz: float = 50.0,
                    level_db: float = 15.0) -> np.ndarray:
    """Periodic arcing / dimmer / SMPS impulses at 2x mains rate, local to each antenna."""
    out = np.zeros((n_ant, n), np.float32)
    period = fs / (2 * line_hz)
    for a in range(n_ant):
        lvl = 10 ** ((level_db + rng.normal(0, 6)) / 20)  # local -> differs per antenna
        phase = rng.uniform(0, period)
        k = np.arange(int(n / period) + 1) * period + phase + rng.normal(0, 0.02 * period, int(n / period) + 1)
        k = k[(k >= 0) & (k < n - 8)].astype(int)
        mod = 1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.05, 1) * k / fs + rng.uniform(0, 6.3))
        pulse = np.array([1.0, -0.7, 0.4, -0.2, 0.1], np.float32)
        for i, p in enumerate(pulse):
            np.add.at(out[a], k + i, lvl * p * mod * rng.standard_normal(k.size).astype(np.float32))
    return out


def tone(n: int, fs: float, freq_hz: float, rng: np.random.Generator, drift_hz: float = 0.0,
         phase_noise_hz: float = 0.0) -> np.ndarray:
    """Complex exponential with linear drift and random-walk phase noise."""
    t = np.arange(n) / fs
    f = freq_hz + drift_hz * (t / max(t[-1], 1e-9) - 0.5)
    if phase_noise_hz > 0:
        f = f + np.cumsum(rng.normal(0, phase_noise_hz / np.sqrt(fs), n))
    ph = 2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)
    return np.exp(1j * ph).astype(np.complex64)


def carrier(n: int, fs: float, freq_hz: float, rng) -> np.ndarray:
    """Birdie / tuner-upper / SMPS spur."""
    return tone(n, fs, freq_hz, rng, drift_hz=float(rng.normal(0, 3)), phase_noise_hz=float(rng.uniform(0, 2))).real


def ssb_splatter(n: int, fs: float, rng, center_hz: float, bw_hz: float = 2400.0) -> np.ndarray:
    """Voice-like band-limited noise with syllabic (3-6 Hz) envelope - adjacent SSB QRM."""
    m = 1 << int(np.ceil(np.log2(n)))
    f = np.fft.rfftfreq(m, 1 / fs)
    spec = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    shape = np.exp(-0.5 * ((f - center_hz) / (bw_hz / 3)) ** 2) / (1 + (f / 800) ** 2) ** 0.5
    x = np.fft.irfft(spec * shape, m)[:n]
    env = np.abs(np.convolve(rng.standard_normal(n), np.hanning(int(fs / 4)), mode="same"))
    env *= rng.random(n // int(fs * 0.3) + 1).repeat(int(fs * 0.3))[:n] > 0.3  # pauses
    x = x * env
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


def fsk(n: int, fs: float, rng, center_hz: float, shift_hz: float, baud: float, tones: int = 2) -> np.ndarray:
    """RTTY (2-FSK 170 Hz, 45.45 Bd) or FT8-like (8-FSK 6.25 Hz, 6.25 Bd) interference."""
    sym_len = max(int(fs / baud), 1)
    syms = rng.integers(0, tones, n // sym_len + 1).repeat(sym_len)[:n]
    f = center_hz + (syms - (tones - 1) / 2) * shift_hz
    ph = 2 * np.pi * np.cumsum(f) / fs
    on = np.ones(n, np.float32)
    if rng.random() < 0.5:  # transmission period that starts/stops inside the window
        a = int(rng.integers(0, n))
        on[: a] = 0 if rng.random() < 0.5 else 1
    return (np.cos(ph) * on).astype(np.float32)


def radar_pulses(n_ant: int, n: int, fs: float, rng, level_db: float = 15.0) -> np.ndarray:
    """OTH radar 'woodpecker': broadband pulses at 10-50 Hz PRF."""
    out = np.zeros((n_ant, n), np.float32)
    prf = rng.uniform(10, 50)
    period = int(fs / prf)
    width = max(int(fs * rng.uniform(0.001, 0.005)), 1)
    lvl = 10 ** (level_db / 20)
    for s in range(int(rng.integers(0, period)), n - width, period):
        burst = rng.standard_normal(width).astype(np.float32) * lvl
        for a in range(n_ant):
            out[a, s:s + width] += burst * rng.uniform(0.5, 1.0)
    return out
