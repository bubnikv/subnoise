"""The diversity overs' channel gain (the oracle's) matches the rendered signal, delayed paths included."""
import numpy as np

from subnoise.eval.conditions import conditions
from subnoise.eval.overs import render_over


def test_gain_matches_signal_on_multipath():
    c = next(c for c in conditions() if c.group == "diversity" and "poor" in c.label.lower())
    ov = render_over(c, 3)
    from subnoise.eval.overs import CENTER_HZ, FS
    # the analytic signal of antenna 0 against gain x unit carrier: during steady key-down their ratio is ~ the
    # (real, positive) envelope, i.e. the phase agrees
    sig = ov.signal[0].astype(np.float64)
    X = np.fft.fft(sig)
    X[len(X) // 2:] = 0
    z = 2 * np.fft.ifft(X)
    g = ov.gain[0]
    strong = np.abs(g) > np.percentile(np.abs(g), 50)
    on = np.abs(z) > 0.5 * np.abs(g)            # key-down where the channel is strong
    m = strong & on
    m[: FS // 10] = m[-FS // 10:] = False
    r = z[m] / g[m]
    k = np.nonzero(m)[0]
    r = r * np.exp(-2j * np.pi * (CENTER_HZ + c.offset_hz) * k / FS)
    coherence = np.abs(np.mean(r / np.abs(r)))
    assert coherence > 0.9, coherence
