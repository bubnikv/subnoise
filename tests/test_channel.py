"""Statistical checks of the Watterson channel (the bugs found in pathsim are exactly these)."""
import numpy as np
import pytest

from subnoise.sim.channel import PRESETS, ChannelModel, Path, apply_channel, gaussian_doppler_process


@pytest.mark.parametrize("spread", [0.1, 1.0, 10.0, 30.0])
def test_unit_power_and_circular(spread):
    rng = np.random.default_rng(1)
    fs = 200  # low rate keeps this cheap; need ~thousands of coherence times for tight stats
    z = np.concatenate([gaussian_doppler_process(fs * 600, fs, spread, rng) for _ in range(16)])
    assert abs(np.mean(np.abs(z) ** 2) - 1.0) < 0.15
    # circular: I and Q equal power and uncorrelated (pathsim Hilbert bug breaks this)
    assert abs(np.mean(z.real ** 2) - np.mean(z.imag ** 2)) < 0.1
    assert abs(np.mean(z.real * z.imag)) < 0.05
    # Rayleigh envelope: mean/rms = sqrt(pi)/2 = 0.886
    r = np.abs(z)
    assert abs(r.mean() / np.sqrt(np.mean(r ** 2)) - 0.886) < 0.02


@pytest.mark.parametrize("spread", [0.5, 2.0, 10.0])
def test_doppler_spread_autocorrelation(spread):
    """Gaussian PSD with sigma_f = spread/2 -> autocorrelation exp(-2 (pi sigma_f tau)^2)."""
    rng = np.random.default_rng(2)
    fs = 400
    z = gaussian_doppler_process(fs * 600, fs, spread, rng)
    sigma_f = spread / 2
    tau = 1.0 / (2 * np.pi * sigma_f)  # theoretical rho = exp(-0.5) = 0.607
    lag = int(round(tau * fs))
    rho = np.real(np.mean(z[lag:] * np.conj(z[:-lag]))) / np.mean(np.abs(z) ** 2)
    assert abs(rho - np.exp(-0.5)) < 0.08, rho


def test_presets_match_ccir():
    assert PRESETS["ccir_poor"].paths[0].doppler_spread_hz == 1.0  # pathsim PR #5
    assert PRESETS["ccir_poor"].paths[1].delay_ms == 2.0
    assert PRESETS["midlat_quiet"].paths[0].doppler_spread_hz == 0.1
    assert PRESETS["midlat_moderate"].paths[1].delay_ms == 1.0


def test_channel_mean_power_preserved():
    rng = np.random.default_rng(3)
    x = np.ones(3200 * 30, np.complex64)
    p = [np.mean(np.abs(apply_channel(x, 3200, PRESETS["ccir_moderate"], 1, rng)) ** 2) for _ in range(40)]
    assert abs(np.mean(p) - 1.0) < 0.15


def test_diversity_correlation():
    rng = np.random.default_rng(4)
    x = np.ones(3200 * 60, np.complex64)
    for rho in (0.0, 0.9):
        m = ChannelModel("t", [Path(0, 2.0)], antenna_correlation=rho)
        y = apply_channel(x, 3200, m, 2, rng)
        c = np.abs(np.mean(y[0] * np.conj(y[1]))) / np.sqrt(np.mean(np.abs(y[0]) ** 2) * np.mean(np.abs(y[1]) ** 2))
        assert abs(c - rho) < 0.2, (rho, c)
