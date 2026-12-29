"""The station study's measurements on the training simulator's own scenes: the same pipeline as
scripts/station_study.py (refine -> baseband -> key-head marks -> analyse), so its biases cancel and the table compares
like for like with the real-air report (scripts/station_study_report.py reads the output).

    python -I scripts/station_study_sim.py --n 800 --out runs/station_study/v2/sim.jsonl

Scenes: subnoise.sim.scene.random_scene_config at full difficulty (the training mix after the curriculum ramp;
p_short 0.3 as the q7 runs, no AGC as an IQ recording), target present; the C++ renderer, 3200 Hz real audio ->
analytic signal, the line refined near the target pitch. Each record also carries the scene's target fading
(max Doppler spread over its paths, Hz; 0 static), keyer and impairment kinds, for a breakdown.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "edge_tests"), str(ROOT)]
KEYERS = ("paddle", "bug", "straight", "cootie")


def analytic(x):
    n = len(x)
    X = np.fft.fft(x.astype(np.float64))
    h = np.zeros(n)
    h[0] = 1
    h[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    return np.fft.ifft(X * h).astype(np.complex64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=800, help="scenes")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--key-model", default="checkpoints/q7_t256s/best.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import station_study as ss
    from kd_posteriors import load_teacher
    from ok1hra_spots import refine
    from subnoise import sim_cpp
    from subnoise.sim.scene import random_scene_config
    model = load_teacher(str(ROOT / a.key_model), "cpu")[0]
    rng = np.random.default_rng(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    found = 0
    with open(a.out, "w") as f:
        for i in range(a.n):
            cfg = random_scene_config(rng, difficulty=1.0, p_short=0.3, p_agc=0.0, p_empty=0.0)
            t = cfg.target
            _, _, audio, *_ = sim_cpp.render(cfg, int(rng.integers(2 ** 31)), rng, keep_audio=True)
            iq = analytic(audio[0])
            fr = refine(iq, cfg.fs, t.pitch_hz, span=15.0)
            r = ss.analyse(ss.baseband(iq, cfg.fs, fr), ss.key_marks(model, iq, cfg.fs, fr, 0.5))
            if not r:
                continue
            found += 1
            paths = t.channel.paths if t.channel is not None else []
            r.update(piece=f"sim{i}", t=0.0, hz=1e9 * i, sim_snr=round(float(t.snr_db), 1),
                     sim_spread=round(max([p.doppler_spread_hz for p in paths], default=0.0), 2),
                     sim_keyer=KEYERS[t.style.keyer] if isinstance(t.style.keyer, int) else str(t.style.keyer),
                     sim_drift=round(float(t.tx.drift_hz_s), 2), sim_chirp=round(float(t.tx.chirp_hz), 1))
            f.write(json.dumps(r, default=float) + "\n")
            if (i + 1) % 50 == 0:
                print(f"{i + 1} scenes, {found} measured", flush=True)
    print(f"done: {a.n} scenes, {found} measured")


if __name__ == "__main__":
    main()
