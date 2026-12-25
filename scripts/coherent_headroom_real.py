"""Coherent tracker headroom on real IQ: key-state detection of strong OK1HRA stations made weak with added noise.

    python -I scripts/coherent_headroom_real.py --n 60 --snrs 3 0 -3 --out runs/coherent/real_v1

Per strong CW Skimmer spot (SNR >= 25 on its scale): 22 s at the refined line, baseband 1 kHz, 5 ms blocks; truth
key state = the clean envelope above half its key-down level; complex white noise added to a per-block SNR (key-
down power over noise power per 5 ms block; 0 dB per block = about -3 dB in 250 Hz); the tracker in three
variants with the same keying prior: non-coherent (no channel memory), within marks (reset at every key-down),
full (gap-dependent resets from the measured coherence). Reported: mean AUC of the filtered key-down probability
per variant and SNR. The real carrier phase, fading and the stations' own coherence breaks are all in the data.
Local data (OK1HRA's recordings): local evaluation only.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", default="/mnt/data/subnoise/derived/ok1hra_spots_v2/index.jsonl")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--snrs", type=float, nargs="+", default=[3.0, 0.0, -3.0])
    ap.add_argument("--doppler", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ok1hra_spots import IQ, meta
    from phase_coherence import baseband
    from subnoise.coherent_track import CoherentTracker, auc, blocks
    rows = [json.loads(l) for l in open(a.index) if json.loads(l)["snr"] >= 25]
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    rng = np.random.default_rng(0)
    res = {s: {"noncoherent": [], "within marks": [], "full": []} for s in a.snrs}
    mms = {}
    for i, r in enumerate(rows):
        mt = meta(Path(str(IQ / r["piece"]) + ".meta"))
        mm = mms.setdefault(r["piece"], np.memmap(IQ / r["piece"], np.complex64, "r"))
        a0, a1 = int((r["t"] - 22 - mt["start"]) * mt["rate"]), int((r["t"] - mt["start"]) * mt["rate"])
        if a0 < 0 or a1 > len(mm):
            continue
        y = baseband(np.asarray(mm[a0:a1]), mt["rate"], r["refined_hz"] - mt["center"])
        z = blocks(y, 1000, 0.005)
        env = np.abs(z)
        hi, lo = np.percentile(env, 97), np.percentile(env, 20)
        if hi < 8 * lo:
            continue
        truth = env > 0.5 * hi
        if truth.mean() < 0.1:
            continue
        p_on = np.mean(np.abs(z[truth]) ** 2)
        zc = z / np.sqrt(p_on)                           # key-down power 1
        for s in a.snrs:
            s2 = 10 ** (-s / 10)
            zn = zc + np.sqrt(s2 / 2) * (rng.normal(size=len(zc)) + 1j * rng.normal(size=len(zc)))
            # residual frequency from the noisy blocks: the keyed carrier's spectral line within +-3 Hz (0.01 Hz grid)
            fg = np.arange(-3, 3.0001, 0.01)
            tt = np.arange(len(zn)) * 0.005
            f_res = fg[np.argmax(np.abs(np.exp(-2j * np.pi * fg[:, None] * tt[None, :]) @ zn))]
            for name, kw in (("noncoherent", dict(doppler=np.inf)), ("within marks", dict(doppler=a.doppler, reset_all=True)),
                             ("full", dict(doppler=a.doppler))):
                pk, _ = CoherentTracker(n=300, seed=i, **kw).run(zn, s2 + np.mean(np.abs(zc[~truth]) ** 2), 1.0, f_res=f_res)
                res[s][name].append(auc(pk, truth))
        print(f"{i + 1} stations", flush=True)
    lines = [f"# Coherent tracker headroom on real IQ ({len(res[a.snrs[0]]['full'])} strong stations, noise added)\n",
             "Mean AUC of the filtered key-down probability against the clean envelope (higher = better).\n",
             "| SNR per 5 ms block | non-coherent | coherent within marks | coherent, measured breaks |", "|---|---|---|---|"]
    for s in a.snrs:
        v = res[s]
        lines.append(f"| {s:+.0f} dB | {np.mean(v['noncoherent']):.4f} | {np.mean(v['within marks']):.4f} | "
                     f"{np.mean(v['full']):.4f} |")
    text = "\n".join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
