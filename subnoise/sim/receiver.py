"""Receiver chain: IF/audio filter, AGC (with pumping on crashes), clipping, ADC quantisation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ReceiverConfig:
    filter_low_hz: float = 300.0
    filter_high_hz: float = 1500.0
    filter_edge_hz: float = 50.0
    agc: bool = True
    agc_attack_ms: float = 2.0
    agc_decay_ms: float = 300.0
    agc_hang_ms: float = 0.0
    agc_target: float = 0.3
    agc_max_gain_db: float = 60.0
    clip_level: float | None = 1.0
    adc_bits: int | None = 16
    blanker_threshold: float | None = None  # noise blanker: zero samples above k * running RMS


def random_receiver(rng: np.random.Generator, pitch_hz: float, fs: float) -> ReceiverConfig:
    bw = float(np.exp(rng.uniform(np.log(100), np.log(2700))))
    lo = max(50.0, pitch_hz - bw * rng.uniform(0.3, 0.7))
    hi = min(fs / 2 - 50, lo + bw)
    r = ReceiverConfig(filter_low_hz=lo, filter_high_hz=max(hi, pitch_hz + 40), filter_edge_hz=float(rng.uniform(10, 150)))
    r.agc = rng.random() < 0.8
    r.agc_attack_ms = float(rng.uniform(0.5, 10))
    r.agc_decay_ms = float(np.exp(rng.uniform(np.log(50), np.log(2000))))
    r.agc_hang_ms = float(rng.choice([0.0, rng.uniform(50, 500)]))
    r.agc_max_gain_db = float(rng.uniform(30, 90))
    r.clip_level = float(rng.uniform(0.5, 3.0)) if rng.random() < 0.3 else None
    r.adc_bits = int(rng.choice([8, 10, 12, 16, 16, 24]))
    r.blanker_threshold = float(rng.uniform(3, 8)) if rng.random() < 0.15 else None
    return r


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, edge: float) -> np.ndarray:
    n = x.shape[-1]
    m = 1 << int(np.ceil(np.log2(n)))
    f = np.fft.rfftfreq(m, 1 / fs)
    up = np.clip((f - (lo - edge / 2)) / edge, 0, 1)
    dn = np.clip(((hi + edge / 2) - f) / edge, 0, 1)
    mask = (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))
    return np.fft.irfft(np.fft.rfft(x, m, axis=-1) * mask, m, axis=-1)[..., :n].astype(np.float32)


def agc(x: np.ndarray, fs: float, cfg: ReceiverConfig, block: int = 8) -> np.ndarray:
    """Peak-tracking AGC computed on short blocks, gain interpolated per sample."""
    n = x.shape[-1]
    nb = n // block
    peaks = np.abs(x[..., : nb * block]).reshape(*x.shape[:-1], nb, block).max(-1)
    a_att = np.exp(-block / (fs * cfg.agc_attack_ms * 1e-3))
    a_dec = np.exp(-block / (fs * cfg.agc_decay_ms * 1e-3))
    hang = int(cfg.agc_hang_ms * 1e-3 * fs / block)
    env = np.empty_like(peaks)
    flat_p = peaks.reshape(-1, nb)
    flat_e = env.reshape(-1, nb)
    for c in range(flat_p.shape[0]):
        e, h = float(flat_p[c, 0]), 0
        p = flat_p[c]
        for i in range(nb):
            v = p[i]
            if v > e:
                e = a_att * e + (1 - a_att) * v
                h = hang
            elif h > 0:
                h -= 1
            else:
                e = a_dec * e + (1 - a_dec) * v
            flat_e[c, i] = e
    max_gain = 10 ** (cfg.agc_max_gain_db / 20)
    gain = np.minimum(cfg.agc_target / np.maximum(env, 1e-12), max_gain)
    t_blocks = (np.arange(nb) + 0.5) * block
    g = np.stack([np.interp(np.arange(n), t_blocks, gr) for gr in gain.reshape(-1, nb)]).reshape(x.shape)
    return (x * g).astype(np.float32)


def noise_blanker(x: np.ndarray, k: float, fs: float, ref_ms: float = 5.0, gate_ms: float = 1.0) -> np.ndarray:
    """Impulse blanker: blank a short gate wherever |x| exceeds k times the RMS of the preceding ref_ms.

    The reference trails the sample, so a sustained carrier raises its own reference and is left alone
    (a sine peaks at sqrt(2) RMS, below any k >= 3); only events much shorter than ref_ms trigger it.
    A hard-keyed edge can still trigger it for about gate_ms, as a real blanker clips key clicks.
    """
    ref = max(int(ref_ms * 1e-3 * fs), 1)
    gate = max(int(gate_ms * 1e-3 * fs), 1)
    p = (x.astype(np.float64)) ** 2
    c = np.cumsum(p, axis=-1)
    c = np.concatenate([np.zeros((*x.shape[:-1], 1)), c], axis=-1)
    n = x.shape[-1]
    i = np.arange(n)
    lo = np.maximum(i - ref, 0)
    cnt = np.maximum(i - lo, 1)
    rms_prev = np.sqrt((c[..., i] - c[..., lo]) / cnt) + 1e-12
    rms_prev[..., :ref] = np.sqrt(np.mean(p[..., :ref], axis=-1, keepdims=True)) + 1e-12
    hit = np.abs(x) > k * rms_prev
    # widen each hit to the gate (the pulse's ring-down in the IF)
    hc = np.concatenate([np.zeros((*x.shape[:-1], 1)), np.cumsum(hit, axis=-1)], axis=-1)
    blank = (hc[..., np.minimum(i + gate, n)] - hc[..., np.maximum(i - gate // 2, 0)]) > 0
    return np.where(blank, 0.0, x).astype(np.float32)


def receive(x: np.ndarray, fs: float, cfg: ReceiverConfig, rng: np.random.Generator) -> np.ndarray:
    """x: [n_ant, n] antenna audio (noise std ~1) -> receiver output audio [n_ant, n]."""
    if cfg.blanker_threshold:
        x = noise_blanker(x, cfg.blanker_threshold, fs)
    y = bandpass(x, fs, cfg.filter_low_hz, cfg.filter_high_hz, cfg.filter_edge_hz)
    if cfg.agc:
        y = agc(y, fs, cfg)
    else:
        y = y * (cfg.agc_target / (np.std(y, axis=-1, keepdims=True) * 3 + 1e-9))
    if cfg.clip_level:
        y = np.clip(y, -cfg.clip_level, cfg.clip_level)
    y = np.clip(y, -1.0, 1.0)
    if cfg.adc_bits:
        q = 2.0 ** (cfg.adc_bits - 1)
        y = np.round(y * q) / q
    return y.astype(np.float32)
