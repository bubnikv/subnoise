"""Multi-resolution input (FeatureConfig.short_win): csim vs the Python reference, the decoder's [T, 22] layout."""
from dataclasses import replace

import numpy as np
import pytest

from subnoise.config import FeatureConfig
from subnoise.features import audio_to_features, running_normalize, stft_complex

csim = pytest.importorskip("subnoise._csim")


def _audio(n=3200 * 6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 3200
    return (rng.standard_normal(n) * 0.3 + np.sin(2 * np.pi * 800 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)


def test_csim_matches_reference():
    x = _audio()
    c = csim.features(x, 1, 0, 128)
    f = FeatureConfig(normalization="running", short_win=128)
    ref = audio_to_features(x, f)
    assert c.shape == ref.shape == (3, 401, 3)
    assert np.abs(c - ref).max() < 1e-4
    # the first two channels are the 80 ms features unchanged
    assert np.array_equal(csim.features(x, 1, 0, 0), c[:2])


def test_short_window_centred_same_bins():
    x = _audio()
    f = FeatureConfig()
    long_, short = stft_complex(x, f), stft_complex(x, replace(f, win_length=128))
    assert long_.shape == short.shape
    # a burst is resolved more sharply in time by the short window
    a, b = np.abs(long_[:, 1]), np.abs(short[:, 1])
    assert np.abs(np.diff(b / b.max())).mean() > np.abs(np.diff(a / a.max())).mean()


def test_tilemaker_22_columns():
    from subnoise.eval.decoder import TileMaker, over_mag
    x = _audio()
    m = over_mag(x, 128)
    assert m.shape[1] == 22
    tile = TileMaker(m, "running", "mag")(0, m.shape[0])
    assert tile.shape == (3, m.shape[0], 3)
    plain = TileMaker(m[:, :11], "running", "mag")(0, m.shape[0])
    assert np.array_equal(tile[:2], plain)
    sl = np.ascontiguousarray(m[:, 11 + 4:11 + 7])
    assert np.allclose(tile[2], running_normalize(sl, FeatureConfig(normalization="running"))[0], atol=1e-5)
