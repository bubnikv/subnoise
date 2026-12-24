"""How much coherent processing could add on top of DeepCW's input: one-element detection.

The ALGORITHM.md §5.3.4 experiment of SDRIAK (hints/sdriak/experiments/cw_bench/coherent_fading.py), with
DeepCW's own evidence as the baseline instead of v3's half-dit sums: the 80 ms Hann STFT frames (hop 15 ms)
whose centres fall in the element, |X|^2 summed (coherent inside 80 ms, energy across frames).

Complex baseband at 200 Hz (hop 3, window 16 samples), complex white noise, the element's complex gain a
Gaussian-Doppler process (flat fading of spread B) or steady, optionally a residual frequency offset (the
tile's +-6.25 Hz). Reports the mean C/N0 (dB-Hz) for AUC 0.90 for the STFT statistic, and the change from it
(positive = better) for:
  whole   |sum z| over the element (one coherent sum)
  blocks  coherent blocks of min(T, 0.213/B), |.|^2 summed (coherence-limited, SDRIAK's K5)
  genie   Re(sum z conj(g)) with the true gain: perfect channel knowledge, the ceiling
SNR500 = C/N0 - 27 dB.
"""
from __future__ import annotations

import numpy as np

FS = 200.0
HOP, WIN = 3, 16
NTR = 3000
rng = np.random.default_rng(5)


def gains(n, B, df):
    t = np.arange(n) / FS
    if B <= 0:
        g = np.exp(1j * rng.uniform(0, 2 * np.pi, (NTR, 1))) * np.ones((1, n))
    else:
        st = np.sqrt(2) / (2 * np.pi * B) * FS
        half = int(np.ceil(4 * st))
        k = np.exp(-0.5 * (np.arange(-half, half + 1) / st) ** 2)
        k /= np.sqrt((k ** 2).sum())
        w = (rng.standard_normal((NTR, n + 2 * half)) + 1j * rng.standard_normal((NTR, n + 2 * half))) / np.sqrt(2)
        m = w.shape[1] + k.size - 1                      # numpy FFT convolution, "valid" part
        full = np.fft.ifft(np.fft.fft(w, m, axis=1) * np.fft.fft(k, m)[None, :], axis=1)
        g = full[:, k.size - 1:w.shape[1]]
    return g * np.exp(2j * np.pi * df * t)[None, :]


def auc(x1, x0):
    a = np.concatenate([x1, x0])
    r = a.argsort().argsort()
    return (r[:len(x1)].sum() - len(x1) * (len(x1) - 1) / 2) / (len(x1) * len(x0))


def run(T_ms, B, df):
    n_el = max(1, int(round(T_ms / 1000 * FS)))
    pre = post = 3 * WIN
    n = pre + n_el + post
    el = slice(pre, pre + n_el)
    g = np.zeros((NTR, n), complex)
    g[:, el] = gains(n_el, B, df)
    w = (rng.standard_normal((2, NTR, n)) + 1j * rng.standard_normal((2, NTR, n))) / np.sqrt(2)   # H1, H0 noise
    win = np.hanning(WIN + 1)[:-1]
    starts = np.arange(0, n - WIN + 1, HOP)
    centres = starts + WIN / 2
    sel = starts[(centres >= pre) & (centres < pre + n_el)]
    if sel.size == 0:
        sel = starts[[np.argmin(np.abs(centres - (pre + n_el / 2)))]]
    lb = n_el if B <= 0 else max(1, min(n_el, int(0.213 / B * FS)))
    nb = n_el // lb

    def stats(z):
        X = np.stack([(z[:, s:s + WIN] * win).sum(1) for s in sel], 1)
        ze = z[:, el]
        return {"stft": (np.abs(X) ** 2).sum(1),
                "whole": np.abs(ze.sum(1)),
                "blocks": (np.abs(ze[:, :nb * lb].reshape(NTR, nb, lb).sum(2)) ** 2).sum(1),
                "genie": (ze * np.conj(g[:, el])).sum(1).real}

    s0 = stats(w[1])
    out = {}
    for name in s0:
        lo, hi = -10.0, 50.0
        for _ in range(14):
            mid = (lo + hi) / 2
            a = np.sqrt(10 ** (mid / 10) / FS)
            if auc(stats(a * g + w[0])[name], s0[name]) >= 0.90:
                hi = mid
            else:
                lo = mid
        out[name] = (lo + hi) / 2
    return out


def main():
    elems = [("dit 45 WPM, 27 ms", 27), ("dit 25 WPM, 48 ms", 48), ("dit 12 WPM, 100 ms", 100),
             ("dah 12 WPM, 300 ms", 300)]
    chans = [("steady", 0, 0), ("steady, 5 Hz off", 0, 5), ("flat 0.1 Hz", 0.1, 0), ("flat 1 Hz", 1, 0),
             ("flat 3 Hz", 3, 0), ("flat 10 Hz", 10, 0)]
    print("C/N0 (dB-Hz) for AUC 0.90 with DeepCW's 80 ms STFT energy; then whole / blocks / genie as the gain "
          "over it (dB, positive = better)\n")
    print("| channel | " + " | ".join(e for e, _ in elems) + " |")
    print("|---|" + "---|" * len(elems))
    for cname, B, df in chans:
        cells = []
        for _, T in elems:
            r = run(T, B, df)
            cells.append(f"{r['stft']:.1f}: {r['stft'] - r['whole']:+.1f} / {r['stft'] - r['blocks']:+.1f} / "
                         f"{r['stft'] - r['genie']:+.1f}")
        print(f"| {cname} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
