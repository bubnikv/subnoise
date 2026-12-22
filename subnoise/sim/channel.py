"""HF ionospheric channel: Watterson tapped-delay-line model + slow QSB, echoes, diversity.

Each path p contributes  g_p * z_p(t) * x(t - tau_p) * exp(j 2 pi fd_p t)
where z_p is a unit-power complex Gaussian process with Gaussian Doppler spectrum
(two-sided spread 2*sigma = doppler_spread_hz, ITU-R F.1487 convention), optionally
with a specular (Rician) component.  Diversity antennas get partially correlated z_p.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Path:
    delay_ms: float = 0.0
    doppler_spread_hz: float = 0.1
    doppler_shift_hz: float = 0.0
    gain_db: float = 0.0
    rician_k_db: float | None = None  # None -> pure Rayleigh; large -> steady


@dataclass
class ChannelModel:
    name: str = "awgn"
    paths: list[Path] = field(default_factory=list)  # empty -> static (no fading)
    qsb_depth_db: float = 0.0  # std of slow log-normal fading
    qsb_period_s: float = 20.0
    antenna_correlation: float = 0.3  # fading correlation between diversity antennas


# CCIR 520-2 / ITU-R F.1487 presets as tabulated by PathSim (AE4JY), with the corrections
# of bubnikv/pathsim PR #5 (ccir-poor 1.0 Hz, midlat-quiet 0.1 Hz, midlat-moderate 1 ms/0.5 Hz).
def _two(delay_ms: float, spread_hz: float, name: str, shift: tuple[float, float] = (0.0, 0.0)) -> ChannelModel:
    return ChannelModel(name, [Path(0.0, spread_hz, shift[0]), Path(delay_ms, spread_hz, shift[1])])


PRESETS: dict[str, ChannelModel] = {
    "static": ChannelModel("static"),
    "ccir_doppler": _two(0.5, 0.2, "ccir_doppler", (10.0, 5.0)),
    "ccir_flutter": _two(0.5, 10.0, "ccir_flutter"),
    "ccir_good": _two(0.5, 0.1, "ccir_good"),
    "ccir_moderate": _two(1.0, 0.5, "ccir_moderate"),
    "ccir_poor": _two(2.0, 1.0, "ccir_poor"),
    "lowlat_quiet": _two(0.5, 0.5, "lowlat_quiet"),
    "lowlat_moderate": _two(2.0, 1.5, "lowlat_moderate"),
    "lowlat_disturbed": _two(6.0, 10.0, "lowlat_disturbed"),
    "midlat_quiet": _two(0.5, 0.1, "midlat_quiet"),
    "midlat_moderate": _two(1.0, 0.5, "midlat_moderate"),
    "midlat_disturbed": _two(2.0, 1.0, "midlat_disturbed"),
    "midlat_disturbed_nvis": _two(7.0, 1.0, "midlat_disturbed_nvis"),
    "highlat_quiet": _two(1.0, 0.5, "highlat_quiet"),
    "highlat_moderate": _two(3.0, 10.0, "highlat_moderate"),
    "highlat_disturbed": _two(7.0, 30.0, "highlat_disturbed"),
    # Beyond the standard tables
    "nvis_rician": ChannelModel("nvis_rician", [Path(0.0, 0.2, rician_k_db=6.0), Path(1.0, 0.5, gain_db=-6.0)]),
    "auroral_buzz": ChannelModel("auroral_buzz", [Path(0.0, 50.0, doppler_shift_hz=5.0), Path(2.0, 40.0, gain_db=-3.0)]),
}
# Sampling weights for random_channel (towards realistic-but-hard)
PRESET_WEIGHTS: dict[str, float] = {
    "static": 0.10, "ccir_doppler": 0.03, "ccir_flutter": 0.05, "ccir_good": 0.08, "ccir_moderate": 0.10,
    "ccir_poor": 0.10, "lowlat_quiet": 0.04, "lowlat_moderate": 0.05, "lowlat_disturbed": 0.04,
    "midlat_quiet": 0.05, "midlat_moderate": 0.06, "midlat_disturbed": 0.07, "midlat_disturbed_nvis": 0.04,
    "highlat_quiet": 0.03, "highlat_moderate": 0.05, "highlat_disturbed": 0.03, "nvis_rician": 0.05,
    "auroral_buzz": 0.03,
}


def gaussian_doppler_process(n: int, fs: float, spread_hz: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-power complex Gaussian process with Gaussian PSD, sigma_f = spread/2, length n at fs."""
    sigma = max(spread_hz, 1e-3) / 2.0
    fs_low = float(min(fs, max(20.0, 16.0 * sigma)))
    n_low = int(np.ceil(n * fs_low / fs)) + 4
    # FFT grid must resolve the Doppler spectrum (>= ~8 bins per sigma) and avoid circular wrap.
    m = 1 << int(np.ceil(np.log2(max(n_low + int(4 * fs_low / sigma), 64))))
    m = min(m, 1 << 20)
    w = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    f = np.fft.fftfreq(m, 1.0 / fs_low)
    h = np.exp(-0.25 * (f / sigma) ** 2)  # |H|^2 = exp(-f^2 / (2 sigma^2))
    shaped = np.fft.ifft(np.fft.fft(w) * h)[:n_low]
    # Analytic normalisation (E|z|^2 = 1) - NOT per realisation, so deep-fade windows survive.
    shaped /= np.sqrt(2.0 * np.sum(h ** 2) / m ** 2 * m)
    if fs_low == fs:
        return shaped[:n].astype(np.complex64)
    t = np.arange(n) * (fs_low / fs)
    return (np.interp(t, np.arange(n_low), shaped.real) + 1j * np.interp(t, np.arange(n_low), shaped.imag)).astype(np.complex64)


def slow_lognormal(n: int, fs: float, depth_db: float, period_s: float, rng: np.random.Generator) -> np.ndarray:
    """Amplitude multiplier for slow QSB (log-normal with correlation time ~ period)."""
    if depth_db <= 0:
        return np.ones(n, np.float32)
    z = gaussian_doppler_process(n, fs, 1.0 / max(period_s, 0.5), rng).real * np.sqrt(2.0)  # ~N(0,1)
    return (10 ** (depth_db * z / 20.0)).astype(np.float32)


def _delay(x: np.ndarray, d_samples: float) -> np.ndarray:
    if d_samples <= 0:
        return x
    i = int(np.floor(d_samples))
    frac = d_samples - i
    y = np.zeros_like(x)
    if i < len(x):
        y[i:] = x[: len(x) - i]
    if frac > 0:
        y2 = np.zeros_like(x)
        if i + 1 < len(x):
            y2[i + 1:] = x[: len(x) - i - 1]
        y = (1 - frac) * y + frac * y2
    return y


def apply_channel(
    x: np.ndarray, fs: float, model: ChannelModel, n_ant: int, rng: np.random.Generator
) -> np.ndarray:
    """x: complex baseband [n] -> [n_ant, n] complex after the channel. Output mean power ~= input."""
    n = len(x)
    out = np.zeros((n_ant, n), np.complex64)
    t = np.arange(n) / fs
    if not model.paths:
        gains = np.exp(1j * rng.uniform(0, 2 * np.pi, n_ant))
        out[:] = gains[:, None] * x[None]
    else:
        p_lin = np.array([10 ** (p.gain_db / 10) for p in model.paths])
        p_lin /= p_lin.sum()
        rho = float(np.clip(model.antenna_correlation, 0.0, 1.0))
        for p, pw in zip(model.paths, p_lin):
            xd = _delay(x, p.delay_ms * 1e-3 * fs)
            common = gaussian_doppler_process(n, fs, p.doppler_spread_hz, rng)
            if p.doppler_shift_hz:
                xd = xd * np.exp(2j * np.pi * p.doppler_shift_hz * t).astype(np.complex64)
            for a in range(n_ant):
                own = gaussian_doppler_process(n, fs, p.doppler_spread_hz, rng)
                z = np.sqrt(rho) * common + np.sqrt(1 - rho) * own
                if p.rician_k_db is not None:
                    k = 10 ** (p.rician_k_db / 10)
                    los = np.exp(1j * rng.uniform(0, 2 * np.pi))
                    z = np.sqrt(k / (k + 1)) * los + np.sqrt(1 / (k + 1)) * z
                out[a] += np.sqrt(pw) * z * xd
    if model.qsb_depth_db > 0:
        common = slow_lognormal(n, fs, model.qsb_depth_db, model.qsb_period_s, rng)
        for a in range(n_ant):
            own = slow_lognormal(n, fs, model.qsb_depth_db, model.qsb_period_s, rng)
            out[a] *= np.sqrt(common * own)
    return out


def random_channel(rng: np.random.Generator, n_ant: int = 1) -> ChannelModel:
    """Sample a channel condition, weighted towards realistic-but-hard."""
    names = list(PRESET_WEIGHTS)
    w = np.array([PRESET_WEIGHTS[k] for k in names])
    base = PRESETS[str(rng.choice(names, p=w / w.sum()))]
    m = ChannelModel(base.name, [Path(**vars(p)) for p in base.paths])
    # Randomise around preset
    for p in m.paths:
        p.doppler_spread_hz *= float(np.exp(rng.normal(0, 0.5)))
        p.delay_ms *= float(rng.uniform(0.5, 1.5))
        p.gain_db += float(rng.normal(0, 2))
        p.doppler_shift_hz += float(rng.normal(0, 0.3))
    # Extra mode: long-delay echo (round-the-world ~137 ms, long path / backscatter)
    if rng.random() < 0.06:
        m.paths.append(Path(float(rng.uniform(20, 140)), float(rng.uniform(0.5, 5)), 0.0, float(rng.uniform(-15, -3))))
        m.name += "+echo"
    if rng.random() < 0.5:
        m.qsb_depth_db = float(rng.uniform(1, 10))
        m.qsb_period_s = float(np.exp(rng.uniform(np.log(3), np.log(60))))
    m.antenna_correlation = float(rng.uniform(0.0, 0.9))
    return m
