"""Spectrogram front-end identical to deepcw-engine `audio_to_spectrogram` + `noise_q90_log1p`."""
from __future__ import annotations

import math

import numpy as np

from .config import FeatureConfig

NOISE_LEVEL_MIN_RELATIVE_TO_PEAK = 1e-3
NOISE_LEVEL_MIN = 1e-5


def stft_magnitude(audio: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """|STFT| restricted to the configured bins. audio: [..., samples] -> [..., frames, bins]."""
    return np.abs(stft_complex(audio, cfg)).astype(np.float32)


def stft_complex(audio: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Complex STFT restricted to the configured bins (linear in the audio, so a signal and its noise
    can be transformed once and mixed at any SNR). audio: [..., samples] -> [..., frames, bins]."""
    n = cfg.fft_length
    if audio.shape[-1] < n:
        raise ValueError(f"audio too short for fft_length={n}")
    pad = n // 2
    widths = [(0, 0)] * (audio.ndim - 1) + [(pad, pad)]
    x = np.pad(audio.astype(np.float32, copy=False), widths, mode="reflect")
    frames = 1 + (x.shape[-1] - n) // cfg.hop_length
    win = np.hanning(n + 1)[:-1].astype(np.float32)
    if cfg.win_length < n:      # a shorter Hann window centred in the frame, zero-padded (the same bins)
        wl = cfg.win_length
        win = np.zeros(n, np.float32)
        win[(n - wl) // 2:(n - wl) // 2 + wl] = np.hanning(wl + 1)[:-1]
    idx = np.arange(n)[None, :] + cfg.hop_length * np.arange(frames)[:, None]
    framed = x[..., idx] * win  # [..., frames, n]
    a, b = cfg.bin_range
    # Direct DFT for the few needed bins is much cheaper than a full rfft.
    k = np.arange(a, b)
    basis = np.exp(-2j * np.pi * np.outer(np.arange(n), k) / n).astype(np.complex64)
    return (framed @ basis).astype(np.complex64)


def noise_level(spec: np.ndarray, quantile: float = 0.9) -> float:
    """noise_qXX_log1p's noise estimate over the whole window."""
    flat = np.sort(spec.reshape(-1))
    rayleigh = math.sqrt(-2.0 * math.log(1.0 - quantile))
    return max(float(flat[math.floor(quantile * (flat.size - 1))]) / rayleigh,
               float(flat[-1]) * NOISE_LEVEL_MIN_RELATIVE_TO_PEAK, NOISE_LEVEL_MIN)


def complex_features(z: np.ndarray, repr_: str, quantile: float = 0.9) -> np.ndarray:
    """Complex bins [frames, bins] -> [3, frames, bins]: L = log1p(|z| / noise) (as normalize), then the phase:
    "logpolar" L cos(phi), L sin(phi); "linear" Re z / noise, Im z / noise. The reference of csim's repr."""
    mag = np.abs(z).astype(np.float32)
    noise = np.float32(noise_level(mag, quantile))
    L = np.log1p(mag / noise).astype(np.float32)
    if repr_ == "logpolar":
        s = np.where(mag > 0, L / np.maximum(mag, np.float32(1e-30)), 0).astype(np.float32)
        a, b = z.real.astype(np.float32) * s, z.imag.astype(np.float32) * s
    elif repr_ == "linear":
        a, b = z.real.astype(np.float32) / noise, z.imag.astype(np.float32) / noise
    else:
        raise ValueError(repr_)
    return np.stack([L, a, b]).astype(np.float32)


def normalize(spec: np.ndarray, quantile: float = 0.9) -> np.ndarray:
    """noise_qXX_log1p normalisation, computed over the whole window (all channels jointly)."""
    flat = np.sort(spec.reshape(-1))
    if flat.size == 0:
        return spec.astype(np.float32, copy=False)
    rayleigh = math.sqrt(-2.0 * math.log(1.0 - quantile))
    noise = max(
        float(flat[math.floor(quantile * (flat.size - 1))]) / rayleigh,
        float(flat[-1]) * NOISE_LEVEL_MIN_RELATIVE_TO_PEAK,
        NOISE_LEVEL_MIN,
    )
    return np.log1p(spec / np.float32(noise)).astype(np.float32, copy=False)


def running_normalize(mag: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """mag [frames, bins] -> [2, frames, bins]: log1p(mag / level) with the q90 level (as normalize) over the
    trailing running_s (recomputed every running_update frames, held in between), and the channel
    log(level / q20 floor). The reference of csim's normalize_running."""
    fps = cfg.sample_rate / cfg.hop_length
    W, warm = max(1, round(cfg.running_s * fps)), max(1, round(cfg.warm_s * fps))
    q, ql = cfg.noise_level_quantile, cfg.floor_quantile
    r_hi, r_lo = math.sqrt(-2.0 * math.log(1.0 - q)), math.sqrt(-2.0 * math.log(1.0 - ql))
    T, nb = mag.shape
    out = np.empty((2, T, nb), np.float32)
    level = np.float32(1.0)
    gain = np.float32(0.0)
    for t in range(T):
        if t % max(1, cfg.running_update):
            out[0, t] = np.log1p(mag[t] / level)
            out[1, t] = gain
            continue
        hi = min(T, max(t + 1, warm))
        v = np.sort(mag[max(0, hi - W):hi].reshape(-1))
        level = np.float32(max(float(v[math.floor(q * (v.size - 1))]) / r_hi, float(v[-1]) * NOISE_LEVEL_MIN_RELATIVE_TO_PEAK,
                               NOISE_LEVEL_MIN))
        floor = np.float32(max(float(v[math.floor(ql * (v.size - 1))]) / r_lo, NOISE_LEVEL_MIN))
        gain = np.log(level / floor)
        out[0, t] = np.log1p(mag[t] / level)
        out[1, t] = gain
    return out


def audio_to_features(audio: np.ndarray, cfg: FeatureConfig, per_channel_norm: bool = True) -> np.ndarray:
    """audio [samples] or [channels, samples] -> [channels, frames, bins] float32 (normalization "running":
    [2 x channels, ...], each antenna's normalised bins then its gain channel)."""
    if audio.ndim == 1:
        audio = audio[None]
    if cfg.input_repr != "mag":
        if cfg.normalization != "window":
            raise ValueError("coherent input needs the window normalisation")
        return np.concatenate([complex_features(z, cfg.input_repr, cfg.noise_level_quantile)
                               for z in stft_complex(audio, cfg)])
    spec = stft_magnitude(audio, cfg)
    if cfg.normalization == "running":
        if cfg.short_win > 0:                   # multi-resolution: per antenna [L, gain, L_short]
            from dataclasses import replace
            short = stft_magnitude(audio, replace(cfg, win_length=cfg.short_win))
            return np.concatenate([np.concatenate([running_normalize(s, cfg), running_normalize(q, cfg)[:1]])
                                   for s, q in zip(spec, short)])
        return np.concatenate([running_normalize(s, cfg) for s in spec])
    if per_channel_norm:
        return np.stack([normalize(s, cfg.noise_level_quantile) for s in spec])
    return normalize(spec, cfg.noise_level_quantile)


def num_frames(n_samples: int, cfg: FeatureConfig) -> int:
    return 1 + n_samples // cfg.hop_length


def output_frames(n_frames: int) -> int:
    return (n_frames - 1) // 2 + 1
