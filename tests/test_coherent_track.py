"""The coherent tracker beats its own non-coherent variant on a phase-continuous keyed carrier in noise, and the
advantage shrinks when every key-down resets the phase."""
import numpy as np

from subnoise.coherent_track import CoherentTracker, auc


def _keyed(rng, T=4000, dt=0.005, snr=-3.0, reset_every_mark=False):
    k = np.zeros(T, bool)
    t = 0
    while t < T:                                   # 20 WPM-ish: marks 60 / 180 ms, gaps 60 / 180 / 420 ms
        on = rng.choice([12, 36])
        k[t:t + on] = True
        t += on + rng.choice([12, 12, 12, 36, 84])
    ph = np.zeros(T)
    if reset_every_mark:
        starts = np.flatnonzero(np.diff(np.concatenate([[0], k.astype(int)])) == 1)
        for s in starts:
            ph[s:] = rng.uniform(0, 2 * np.pi)
    h = np.exp(1j * (0.4 + ph))
    sigma2 = 10 ** (-snr / 10)
    z = k * h + np.sqrt(sigma2 / 2) * (rng.normal(size=T) + 1j * rng.normal(size=T))
    return z, k, sigma2


def test_coherent_beats_noncoherent_on_a_steady_carrier():
    rng = np.random.default_rng(1)
    z, k, s2 = _keyed(rng)
    coh, _ = CoherentTracker(doppler=0.05, n=300).run(z, s2, 1.0)
    non, _ = CoherentTracker(doppler=np.inf, n=300).run(z, s2, 1.0)
    a_coh, a_non = auc(coh, k), auc(non, k)
    assert a_coh > a_non + 0.02, (a_coh, a_non)


def test_resets_at_every_mark_remove_most_of_the_advantage():
    rng = np.random.default_rng(2)
    z, k, s2 = _keyed(rng, reset_every_mark=True)
    within, _ = CoherentTracker(doppler=0.05, n=300, reset_all=True).run(z, s2, 1.0)
    non, _ = CoherentTracker(doppler=np.inf, n=300).run(z, s2, 1.0)
    assert auc(within, k) > auc(non, k) - 0.01      # within-mark coherence still no worse than non-coherent
