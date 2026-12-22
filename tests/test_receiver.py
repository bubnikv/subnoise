import numpy as np

from subnoise.sim.receiver import noise_blanker


def _keyed(fs=3200, n=3200 * 4, rise_ms=5.0, amp=30.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    key = (np.floor(t / 0.3) % 2 == 0).astype(float)  # 0.3 s on / off
    r = max(int(rise_ms * 1e-3 * fs), 1)
    key = np.convolve(key, np.ones(r) / r, mode="same")
    x = amp * key * np.sin(2 * np.pi * 800 * t) + rng.normal(0, 1, n)
    return x[None].astype(np.float32), key


def test_blanker_leaves_strong_keyed_carrier():
    for k in (3.0, 5.0, 8.0):
        x, key = _keyed()
        y = noise_blanker(x, k, 3200)
        on = key > 0.99
        lost = np.mean(y[0, on] == 0)
        assert lost < 0.002, (k, lost)


def test_blanker_removes_impulses():
    x, _ = _keyed(amp=0.0)
    idx = np.arange(500, x.shape[1], 997)
    x[0, idx] = 200.0
    y = noise_blanker(x, 5.0, 3200)
    assert np.all(y[0, idx] == 0)
    assert np.mean(y[0] == 0) < 0.02
