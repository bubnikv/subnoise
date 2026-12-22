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
    idx = np.arange(n)[None, :] + cfg.hop_length * np.arange(frames)[:, None]
    framed = x[..., idx] * win  # [..., frames, n]
    a, b = cfg.bin_range
    # Direct DFT for the few needed bins is much cheaper than a full rfft.
    k = np.arange(a, b)
    basis = np.exp(-2j * np.pi * np.outer(np.arange(n), k) / n).astype(np.complex64)
    return (framed @ basis).astype(np.complex64)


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


def audio_to_features(audio: np.ndarray, cfg: FeatureConfig, per_channel_norm: bool = True) -> np.ndarray:
    """audio [samples] or [channels, samples] -> [channels, frames, bins] float32."""
    if audio.ndim == 1:
        audio = audio[None]
    spec = stft_magnitude(audio, cfg)
    if per_channel_norm:
        return np.stack([normalize(s, cfg.noise_level_quantile) for s in spec])
    return normalize(spec, cfg.noise_level_quantile)


def num_frames(n_samples: int, cfg: FeatureConfig) -> int:
    return 1 + n_samples // cfg.hop_length


def output_frames(n_frames: int) -> int:
    return (n_frames - 1) // 2 + 1
