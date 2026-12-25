"""Are real CW transmissions phase-coherent across marks? Measured on OK1HRA's CQ WW IQ (96 kHz).

    python -I scripts/phase_coherence.py --min-snr 25 --n 300 --out runs/phase_coherence/v1

For strong CW Skimmer spots (ok1hra_spots v2 index): the 22 s before the spot is shifted to baseband at the
refined line, low-passed to +-150 Hz and decimated to 1 kHz; marks are runs of the envelope above half its
key-down level (>= 25 ms); each mark's complex mean z_k (5 ms trimmed at each end) at its mid time t_k. For each
pair of consecutive marks the frequency is fitted over the marks within +-1 s (maximum of |sum z_j e^{-2 pi i f
t_j}| over +-3 Hz), and the pair is coherent when the phase change, after that frequency, is under 30 degrees.
The same statistic on the marks with scrambled phases is the null (the fit itself makes some random pairs agree).
Reported by gap length: element gaps (< 150 ms), letter gaps (150-400 ms), word gaps (> 400 ms): full break-in
would break coherence even inside a character; a transmitter held in TX for the over would not.
Local data (OK1HRA's recordings): local evaluation only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FS_BB = 1000


def baseband(iq: np.ndarray, rate: float, f_off: float) -> np.ndarray:
    n = len(iq)
    X = np.fft.fft(iq.astype(np.complex128) * np.exp(-2j * np.pi * f_off * np.arange(n) / rate))
    f = np.fft.fftfreq(n, 1 / rate)
    X[np.abs(f) > 150] = 0
    m = int(round(n * FS_BB / rate))
    Y = np.concatenate([X[:m // 2], X[-(m - m // 2):]])       # keep |f| < FS_BB / 2
    return np.fft.ifft(Y) * (m / n)


def marks_of(y: np.ndarray):
    env = np.convolve(np.abs(y), np.ones(5) / 5, mode="same")
    hi, lo = np.percentile(env, 97), np.percentile(env, 20)
    if hi < 8 * lo:                                            # ~18 dB key-down over floor at least
        return []
    on = env > 0.5 * hi
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    out = []
    for a, b in zip(starts, ends):
        if b - a >= 25:
            z = y[a + 5:b - 5].mean()
            out.append(((a + b) / 2 / FS_BB, z, a / FS_BB, b / FS_BB))
    return out


def pair_stats(marks, rng, scramble=False):
    t = np.array([m[0] for m in marks])
    z = np.array([m[1] for m in marks])
    if scramble:
        z = np.abs(z) * np.exp(2j * np.pi * rng.uniform(size=len(z)))
    fgrid = np.arange(-3, 3.0001, 0.01)
    res = []
    for k in range(len(marks) - 1):
        gap = marks[k + 1][2] - marks[k][3]
        w = np.abs(t - t[k]) <= 1.0
        if w.sum() < 4:
            continue
        E = np.exp(-2j * np.pi * fgrid[:, None] * t[w][None, :])
        f = fgrid[np.argmax(np.abs(E @ z[w]))]
        d = np.angle(z[k + 1] * np.exp(-2j * np.pi * f * t[k + 1]) * np.conj(z[k] * np.exp(-2j * np.pi * f * t[k])))
        res.append((gap, abs(np.degrees(d))))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", default="/mnt/data/subnoise/derived/ok1hra_spots_v2/index.jsonl")
    ap.add_argument("--min-snr", type=int, default=25)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ok1hra_spots import IQ, meta
    rows = [json.loads(l) for l in open(a.index) if json.loads(l)["snr"] >= a.min_snr]
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    rng = np.random.default_rng(0)
    os.makedirs(a.out, exist_ok=True)
    per = []
    mms = {}
    for i, r in enumerate(rows):
        cf = IQ / r["piece"]
        mt = meta(Path(str(cf) + ".meta"))
        if r["piece"] not in mms:
            mms[r["piece"]] = np.memmap(cf, np.complex64, "r")
        mm = mms[r["piece"]]
        a0, a1 = int((r["t"] - 22 - mt["start"]) * mt["rate"]), int((r["t"] - mt["start"]) * mt["rate"])
        if a0 < 0 or a1 > len(mm):
            continue
        y = baseband(np.asarray(mm[a0:a1]), mt["rate"], r["refined_hz"] - mt["center"])
        mk = marks_of(y)
        if len(mk) < 12:
            continue
        real, null = pair_stats(mk, rng), pair_stats(mk, rng, scramble=True)
        per.append({"id": r["id"], "band": r["band"], "snr": r["snr"], "wpm": r["wpm"], "marks": len(mk),
                    "real": real, "null": null})
        if (i + 1) % 25 == 0:
            print(f"{i + 1} spots, {len(per)} usable", flush=True)
    with open(Path(a.out) / "pairs.jsonl", "w") as f:
        for p in per:
            f.write(json.dumps(p) + "\n")
    summary(per, Path(a.out) / "summary.md")


def summary(per, out_md):
    bins = [("element gap < 150 ms", 0, 0.15), ("letter gap 150-400 ms", 0.15, 0.4), ("word gap > 400 ms", 0.4, 99)]
    lines = [f"# Phase coherence across marks, OK1HRA CQ WW IQ ({len(per)} strong stations)\n",
             "Share of consecutive mark pairs whose phase change (after a +-1 s frequency fit) is under 30 degrees; "
             "null = the same with the marks' phases scrambled.\n",
             "| gap | pairs | real | null |", "|---|---|---|---|"]
    for name, lo, hi in bins:
        r = [d for p in per for g, d in p["real"] if lo <= g < hi]
        n = [d for p in per for g, d in p["null"] if lo <= g < hi]
        if r:
            lines.append(f"| {name} | {len(r)} | {100 * np.mean(np.array(r) < 30):.1f} % | "
                         f"{100 * np.mean(np.array(n) < 30):.1f} % |")
    # per station: coherent when >= 70 % of its element-gap pairs agree
    lines += ["", "Per station (element gaps): share of stations with >= 70 % / >= 50 % of pairs coherent, by band:", "",
              "| band | stations | >= 70 % | >= 50 % | null >= 50 % |", "|---|---|---|---|---|"]
    by = collections.defaultdict(list)
    for p in per:
        r = [d for g, d in p["real"] if g < 0.15]
        n = [d for g, d in p["null"] if g < 0.15]
        if len(r) >= 8:
            by[p["band"]].append((np.mean(np.array(r) < 30), np.mean(np.array(n) < 30)))
            by["all"].append(by[p["band"]][-1])
    for b in sorted(by, key=lambda s: (s == "all", s)):
        v = np.array(by[b])
        lines.append(f"| {b} | {len(v)} | {100 * np.mean(v[:, 0] >= 0.7):.0f} % | {100 * np.mean(v[:, 0] >= 0.5):.0f} % | "
                     f"{100 * np.mean(v[:, 1] >= 0.5):.0f} % |")
    text = "\n".join(lines)
    print(text)
    Path(out_md).write_text(text + "\n")


if __name__ == "__main__":
    main()
