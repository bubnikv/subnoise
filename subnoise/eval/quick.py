"""A small fixed subset of the eval grid for the training loop: rendered once, decoded at every
evaluation in a few seconds. The full grid is scripts/eval_bench.py."""
from __future__ import annotations

import numpy as np

from ..features import stft_complex
from .decoder import WIDE, Decoder
from .overs import Condition, render_over, snr500_amplitude
from .score import payload_errors

# (label, condition, SNR500 points): near each condition's 10 % point for e04 narrow, and one high SNR
# for the floor.
QUICK = [
    ("12 WPM", Condition("q", "12 WPM", wpm=12, text="random"), (-6.0, -3.0, 10.0)),
    ("25 WPM", Condition("q", "25 WPM", wpm=25), (-6.0, -3.0, 10.0)),
    ("45 WPM", Condition("q", "45 WPM", wpm=45), (0.0, 3.0, 10.0)),
    ("ITU poor", Condition("q", "ITU poor", fade="itu:poor"), (5.0, 10.0, 20.0)),
    ("flat 3 Hz", Condition("q", "flat 3 Hz", fade="flat:3"), (10.0, 20.0)),
    ("flat 10 Hz", Condition("q", "flat 10 Hz", fade="flat:10"), (10.0, 20.0)),
    ("drift 2 Hz/s", Condition("q", "drift 2 Hz/s", drift_hz_s=2.0), (0.0, 10.0)),
    ("jitter 30 %", Condition("q", "jitter 30 %", jitter=0.3), (-3.0, 10.0)),
]


class QuickBench:
    def __init__(self, overs: int = 8, seed0: int = 100_000):
        self.items = []   # (key, payload, mag)
        for label, c, snrs in QUICK:
            for s in range(overs):
                ov = render_over(c, seed0 + s)
                S, N = stft_complex(ov.signal, WIDE), stft_complex(ov.noise, WIDE)
                for snr in snrs:
                    mix = (snr500_amplitude(snr) * S + N).astype(np.complex64)     # complex: coherent models
                    self.items.append((f"{label} @{snr:+g}", ov.payload, mix))

    def __call__(self, model, device: str | None = None) -> dict[str, float]:
        """Payload CER per 'condition @SNR', plus 'mean' over them. Leaves the model in eval mode."""
        dec = Decoder(model, device=device)
        hyps = dec.decode_many([m if dec.wants_complex else np.abs(m).astype(np.float32) for _, _, m in self.items])
        tot: dict[str, list[int]] = {}
        for (key, pay, _), hyp in zip(self.items, hyps):
            t = tot.setdefault(key, [0, 0])
            t[0] += len(pay)
            t[1] += payload_errors(pay, hyp)
        out = {k: e / n for k, (n, e) in tot.items()}
        out["mean"] = float(np.mean(list(out.values())))
        return out
