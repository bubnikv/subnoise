"""Does scripts/station_study.py measure what it claims? Synthetic CW with known SNR, speed, drift, Doppler spread,
chirp and phase resets through the same pipeline (refine -> baseband -> key-head marks -> analyse), measured vs true.

    python -I scripts/station_study_calib.py --n 8 --out runs/station_study/calib.md

Signal: complex IQ at 8 kHz, the line at +1 kHz; raised-cosine edges 5 ms; white complex noise, SNR500 = key-down
power over the noise in 500 Hz. Doppler spread B (Hz, 2 sigma of a Gaussian spectrum): the tone times a complex
Gaussian process with that spectrum, unit power -> true coherence at lag tau exp(-2 pi^2 (B/2)^2 tau^2) (an ideal
measurement; the estimator's own bias shows in the clean rows). Chirp: +C Hz decaying with 8 ms at each key-down.
Phase reset per element / per word: a new random phase (full / semi break-in).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "edge_tests"), str(ROOT)]
RATE, F0 = 8000, 1000.0

SCEN = [  # name, drift Hz/s, spread Hz, chirp Hz, reset (None / element / word)
    ("clean", 0, 0, 0, None),
    ("drift 0.5 Hz/s", 0.5, 0, 0, None),
    ("drift 2 Hz/s", 2.0, 0, 0, None),
    ("spread 0.2 Hz", 0, 0.2, 0, None),
    ("spread 1 Hz", 0, 1.0, 0, None),
    ("spread 3 Hz", 0, 3.0, 0, None),
    ("spread 10 Hz", 0, 10.0, 0, None),
    ("chirp 20 Hz", 0, 0, 20.0, None),
    ("reset per word", 0, 0, 0, "word"),
    ("reset per element", 0, 0, 0, "element"),
]


def synth(rng, prng, wpm, snr500, drift, spread, chirp, reset):
    from cutchar import call, keying, WORDS
    text = " ".join(prng.choice([call(prng), prng.choice(WORDS), "5NN", call(prng)]) for _ in range(6))
    marks, T = keying(text, wpm)
    pre = 1.0
    n = int((T + 2 * pre) * RATE)
    t = np.arange(n) / RATE
    env = np.zeros(n)
    r = 0.005
    for a, b, *_ in marks:
        a, b = a + pre, b + pre
        m = (t >= a - r) & (t <= b + r)
        tt = t[m]
        env[m] = np.clip(np.minimum((tt - (a - r)) / (2 * r), ((b + r) - tt) / (2 * r)), 0, 1)
    env = 0.5 - 0.5 * np.cos(np.pi * env)
    f = F0 + drift * (t - t[-1] / 2)
    if chirp:
        age = np.full(n, 1e9)
        for a, b, *_ in marks:
            m = (t >= a + pre - r) & (t <= b + pre + r)
            age[m] = t[m] - (a + pre - r)
        f = f + chirp * np.exp(-age / 0.008)
    ph = 2 * np.pi * np.cumsum(f) / RATE
    if reset:
        jumps = np.zeros(n)
        prev_w = None
        for a, b, (wi, ci), ei in marks:
            if reset == "element" or wi != prev_w:
                jumps[int((a + pre - 2 * r) * RATE)] = rng.uniform(0, 2 * np.pi)
            prev_w = wi
        ph = ph + np.cumsum(jumps)
    s = env * np.exp(1j * ph)
    if spread:
        sig = spread / 2.0
        g = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        G = np.fft.fft(g)
        fr = np.fft.fftfreq(n, 1 / RATE)
        G *= np.exp(-fr ** 2 / (4 * sig ** 2))            # power spectrum exp(-f^2 / 2 sig^2)
        g = np.fft.ifft(G)
        s = s * g / np.sqrt(np.mean(np.abs(g) ** 2))
    sigma2 = 1.0
    A = np.sqrt(10 ** (snr500 / 10) * sigma2 * 500 / RATE)
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return (A * s + noise).astype(np.complex64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=8, help="signals per cell")
    ap.add_argument("--snr", type=float, nargs="+", default=[6, 10, 20, 30])
    ap.add_argument("--wpm", type=float, nargs="+", default=[20, 32])
    ap.add_argument("--key-model", default="checkpoints/q7_t256s/best.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import station_study as ss
    from kd_posteriors import load_teacher
    from ok1hra_spots import refine
    model = load_teacher(str(ROOT / a.key_model), "cpu")[0]
    rng, prng = np.random.default_rng(7), random.Random(7)
    keys = ["snr500", "wpm", "dahdit", "cv_dit", "drift_hz_s", "jitter_hz", "chirp_hz", "coh10", "coh20", "coh40", "coh80"]
    lines = ["| scenario | true SNR | WPM | found | " + " | ".join(keys) + " | element / letter / word coherent |",
             "|" + "---|" * (len(keys) + 5)]
    for name, drift, spread, chirp, reset in SCEN:
        for snr in a.snr:
            for wpm in a.wpm:
                rs = []
                for _ in range(a.n):
                    iq = synth(rng, prng, wpm, snr, drift, spread, chirp, reset)
                    fr = refine(iq, RATE, F0, span=15.0)
                    r = ss.analyse(ss.baseband(iq, RATE, fr), ss.key_marks(model, iq, RATE, fr, 0.5))
                    if r:
                        rs.append(r)
                def m(k):
                    v = [x[k] for x in rs if x.get(k) is not None]
                    return f"{np.median(v):.2f}" if v else "-"
                pc = []
                for kind in ("element", "letter", "word"):
                    nn = sum(x["pairs"][kind][0] for x in rs)
                    kk = sum(x["pairs"][kind][1] for x in rs)
                    pc.append(f"{100 * kk / nn:.0f} %" if nn else "-")
                lines.append(f"| {name} | {snr:g} | {wpm:g} | {len(rs)}/{a.n} | " + " | ".join(m(k) for k in keys)
                             + " | " + " / ".join(pc) + " |")
                print(lines[-1], flush=True)
    th = "Ideal coherence for a Gaussian Doppler spectrum of spread B (2 sigma): " + "; ".join(
        f"B {b:g} Hz: " + " / ".join(f"{np.exp(-2 * np.pi ** 2 * (b / 2) ** 2 * (tau / 1000) ** 2):.2f}" for tau in (10, 20, 40, 80))
        for b in (0.2, 1.0, 3.0, 10.0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("# station_study calibration (synthetic, known truth)\n\n" + th + " (tau 10 / 20 / 40 / 80 ms)\n\n"
                           + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
