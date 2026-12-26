"""Recorded noise beds from OK1HRA's IQ: real band noise in place of the simulator's white floor (train.py --noise-bed).

    python -I scripts/ok1hra_noisebed.py --iq /mnt/data/subnoise/ok1hra/iq-2026-12-23 ... \
        --out /mnt/data/subnoise/derived/noisebed/beds_v1.npy --per-piece 300

Each bed is 12 s of 3200 Hz real audio (38,400 samples), the simulator's scene audio before its signals: a line of
the IQ (a random frequency, not near the edges or DC) moved to 800 Hz, the tile's centre, exactly as the decoders'
front end does (ok1hra_spots.render, decode_wav.to_tile_rate). A line qualifies only if no keyed signal is found
within +-75 Hz of it during those 12 s (a 25 Hz / 20 ms spectrogram, cells 8 dB over the bin's median in > 10 % of a
second; ~ -5 dB SNR500) and its floor is within 10 dB of the band's
median (no dead spectrum outside the receiver's passband). What remains is the band's noise as it is: QRN crashes,
impulsive and non-Gaussian noise, the noise's own fading, signals too weak to see, the receiver's artefacts.

Scale: the median power of 12.5 Hz cells within +-50 Hz of 800 Hz (robust to whatever is in the bed) is set to that
of the simulator's unit white floor, so SNR500 keeps its meaning against the bed's typical floor. Stored float16
[n, 38400] (+ a .jsonl with each bed's source). The held-out evaluation days (29 Nov and 17 Oct 2026) are skipped.
Local data (OK1HRA's recordings): local training only, never committed or redistributed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
WIN_S, FS = 12.0, 3200
N = int(WIN_S * FS)
HELD_OUT = ("-20261129-", "-20261017-")   # evaluation days: 29 Nov (CQ WW replay slices), 17 Oct (ordinary day)


def floor_scale(x: np.ndarray) -> float:
    """The gain that puts the median 12.5 Hz cell power within +-50 Hz of 800 Hz at the unit white floor's."""
    nfft, hop = 256, 128
    w = np.hanning(nfft)
    nfr = (len(x) - nfft) // hop + 1
    idx = np.arange(nfr)[:, None] * hop + np.arange(nfft)[None, :]
    P = np.abs(np.fft.rfft(x[idx] * w, axis=1)) ** 2
    b0, b1 = int(750 / FS * nfft), int(850 / FS * nfft) + 1
    med = np.median(P[:, b0:b1])
    return float(np.sqrt(np.log(2) * np.sum(w ** 2) / max(med, 1e-30)))   # white: median = ln 2 x mean


def quiet_lines(P, nfft, hop, rate, t0_fr, n_fr, guard_hz=75.0, min_db=8.0, active=0.1, rng=None, tries=40):
    """Candidate line offsets (Hz) with no keyed cell within +-guard_hz in frames [t0_fr, t0_fr + n_fr). Keyed:
    over the bin's median by min_db (bare noise: ~1 % of cells; a carrier 8 dB over it in 25 Hz is ~ -5 dB SNR500)."""
    floor = np.median(P, axis=0) + 1e-20
    band_med = np.median(floor)
    keyed = P[t0_fr:t0_fr + n_fr] > floor * 10 ** (min_db / 10)
    fpc = int(round(rate / hop))
    nc = keyed.shape[0] // fpc
    cell = keyed[:nc * fpc].reshape(nc, fpc, -1).mean(1) > active          # [seconds, bins]
    busy = cell.any(0)
    g = int(np.ceil(guard_hz / (rate / nfft)))
    out = []
    for _ in range(tries):
        f = rng.uniform(-0.42, 0.42) * rate
        if abs(f) < 300:
            continue
        j = int(round(f / (rate / nfft))) + nfft // 2
        if busy[max(0, j - g):j + g + 1].any():
            continue
        if abs(10 * np.log10(floor[j] / band_med)) > 10:
            continue
        out.append(f)
    return out


def save(path: Path, beds, rows) -> None:
    """A piece's beds (possibly none) and their sources; the .npy last (it marks the piece done)."""
    with open(path.with_suffix(".jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, np.stack(beds) if beds else np.zeros((0, N), np.float16))
    os.replace(tmp, path)


def combine(parts: Path, out: Path) -> None:
    """All parts into one beds file (+ .jsonl), written aside and renamed (a reader keeps the old file)."""
    files = sorted(f for f in parts.glob("*.npy") if not f.name.endswith(".tmp.npy"))
    sizes = [np.load(f, mmap_mode="r").shape[0] for f in files]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(sum(sizes), N))
    i = 0
    with open(out.with_suffix(".jsonl.tmp"), "w") as fh:
        for f, n in zip(files, sizes):
            arr[i:i + n] = np.load(f)
            i += n
            fh.write(f.with_suffix(".jsonl").read_text())
    arr.flush()
    del arr
    os.replace(tmp, out)
    os.replace(out.with_suffix(".jsonl.tmp"), out.with_suffix(".jsonl"))
    print(f"{i} beds from {len(files)} pieces -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iq", nargs="+", required=True, help="IQ directories (pieces *.cf32 with .meta)")
    ap.add_argument("--out", required=True, help="beds .npy (float16 [n, 38400])")
    ap.add_argument("--parts", default=None,
                    help="resumable: each piece's beds in PARTS/<piece>.npy (+ .jsonl), pieces done are skipped, a "
                         "piece's draws seeded from its name; --out is then rebuilt from all parts")
    ap.add_argument("--per-piece", type=int, default=300)
    ap.add_argument("--chunks", type=int, default=30, help="12 s stretches per piece, evenly spread")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import decode_wav as dw
    from ok1hra_spots import meta, render
    from ok1hra_unlabeled import spectrogram
    rng = np.random.default_rng(a.seed)
    pieces = sorted(p for d in a.iq for p in Path(d).glob("*.cf32")
                    if (Path(str(p) + ".ok").exists() or not Path(str(p) + ".part").exists())
                    and not any(h in p.name for h in HELD_OUT))
    beds, rows = [], []
    parts = Path(a.parts) if a.parts else None
    if parts:
        parts.mkdir(parents=True, exist_ok=True)
    for cf in pieces:
        if parts:
            if (parts / (cf.stem + ".npy")).exists():
                continue
            rng = np.random.default_rng([a.seed, int(hashlib.sha256(cf.name.encode()).hexdigest()[:12], 16)])
            beds, rows = [], []
        mt = meta(Path(str(cf) + ".meta"))
        rate = mt["rate"]
        mm = np.memmap(cf, np.complex64, "r")
        dur = len(mm) / rate
        if dur < 4 * WIN_S:
            continue
        n_ch = max(1, min(a.chunks, int(dur // (2 * WIN_S))))
        per = max(1, a.per_piece // n_ch)
        got = 0
        for s0 in np.linspace(0, dur - 3 * WIN_S, n_ch):
            # 36 s of spectrogram for the floor, the bed from its middle 12 s
            seg = np.asarray(mm[int(s0 * rate):int((s0 + 3 * WIN_S) * rate)])
            P, nfft, hop = spectrogram(seg, rate)
            fr0 = int(round(WIN_S * rate / hop))
            iq = seg[int(WIN_S * rate):int(2 * WIN_S * rate)]
            for f in quiet_lines(P, nfft, hop, rate, fr0, int(round(WIN_S * rate / hop)), rng=rng)[:per]:
                x = dw.to_tile_rate(render(iq, rate, f, half_bw=650.0), 8000, 700.0)[:N]
                if len(x) < N:
                    continue
                x = x * floor_scale(x)
                if not np.isfinite(x).all() or np.abs(x).max() > 6e4:
                    continue
                beds.append(x.astype(np.float16))
                rows.append({"piece": cf.name, "t": mt["start"] + s0 + WIN_S, "hz": mt["center"] + f})
                got += 1
        print(f"{cf.name}: {got} beds", flush=True)
        if parts:
            save(parts / (cf.stem + ".npy"), beds, rows)
    if parts:
        combine(parts, Path(a.out))
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack(beds))
    with open(out.with_suffix(".jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(beds)} beds -> {out}")


if __name__ == "__main__":
    main()
