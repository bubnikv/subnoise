"""Unlabeled real training windows from OK1HRA's IQ (any session): the distillation pool (train.py --kd-data).

    python -I scripts/ok1hra_unlabeled.py --iq /mnt/data/subnoise/ok1hra/iq-2026-12-18 \
        --out /mnt/data/subnoise/derived/ok1hra_unl_r --input-norm running --per-piece 4000

No text and no spot information: keyed lines are found blind (as skimmer_replay.py: a 25 Hz / 20 ms spectrogram,
each bin against its own noise floor, active cells joined into transmissions), and 12 s windows are cut around
them (a random lead of 0-3 s before a transmission's start; long transmissions every 10 s), rendered to 8 kHz audio
at the line (ok1hra_spots.render, the line refined within +-15 Hz) and turned into the model's tile (the harvest's
front end). Stretches are sampled evenly over each piece (--chunk-s each), so every hour contributes. Shards as
the harvest's (kind 2: unlabeled, empty targets). Any sample rate (96 or 384 kHz): the spectrogram is sized from it.
The held-out evaluation days (29 Nov 2026, the replay slices; 17 Oct 2026, the ordinary-day set) are skipped unless
--keep-held-out.
Local data (OK1HRA's recordings): local training only, never committed or redistributed.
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
WIN_S = 12.0
HELD_OUT = ("-20261129-", "-20261017-")   # evaluation days: 29 Nov (CQ WW replay slices), 17 Oct (ordinary day)


def spectrogram(iq: np.ndarray, rate: float):
    """[frames, nfft] power, fftshifted; 25 Hz bins, 20 ms frames at any rate."""
    nfft, hop = int(round(rate / 25)), int(round(rate / 50))
    w = np.hanning(nfft).astype(np.float32)
    nfr = (len(iq) - nfft) // hop + 1
    out = np.empty((nfr, nfft), np.float32)
    for a in range(0, nfr, 256):
        b = min(nfr, a + 256)
        idx = np.arange(a, b)[:, None] * hop + np.arange(nfft)[None, :]
        out[a:b] = np.fft.fftshift(np.abs(np.fft.fft(iq[idx] * w, axis=1)) ** 2, axes=1)
    return out, nfft, hop


def transmissions(P, nfft, hop, rate, min_db=12.0, active=0.2, gap_s=6, min_cells=3):
    """skimmer_replay.find_transmissions with the sizes of this rate: [(t0, t1, f_offset_hz)]."""
    floor = np.percentile(P, 20, axis=0) + 1e-20
    keyed = P > floor * 10 ** (min_db / 10)
    fpc = int(round(rate / hop))
    nc = keyed.shape[0] // fpc
    cell = keyed[:nc * fpc].reshape(nc, fpc, -1).mean(1) > active
    score = P[:nc * fpc].reshape(nc, fpc, -1).mean(1)
    peak = cell & (score >= np.roll(score, 1, 1)) & (score >= np.roll(score, -1, 1))
    events, open_ = [], {}
    for c in range(nc):
        for j in np.flatnonzero(peak[c]):
            key = next((k for k in open_ if abs(k - j) <= 2), None)
            if key is None:
                open_[j] = [c, c, [j]]
            else:
                e = open_.pop(key)
                e[1] = c
                e[2].append(j)
                open_[int(np.median(e[2]))] = e
        for k in [k for k, e in open_.items() if c - e[1] > gap_s]:
            events.append(open_.pop(k))
    events += list(open_.values())
    return sorted((c0 * 1.0, (c1 + 1) * 1.0, (int(np.median(b)) - nfft // 2) * rate / nfft)
                  for c0, c1, b in events if len(b) >= min_cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iq", nargs="+", required=True, help="IQ directories (pieces *.cf32 with .meta)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--input-norm", default="running", choices=("running", "window"))
    ap.add_argument("--per-piece", type=int, default=4000, help="windows at most per piece")
    ap.add_argument("--chunk-s", type=float, default=60.0, help="seconds per sampled stretch")
    ap.add_argument("--chunks", type=int, default=40, help="stretches per piece, evenly spread")
    ap.add_argument("--keep-held-out", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--short-win-ms", type=float, default=0.0,
                    help="> 0 (--input-norm running): + the multi-resolution channel (train.py --short-win-ms)")
    a = ap.parse_args()
    short_win = int(round(a.short_win_ms * 1e-3 * 3200))
    import decode_wav as dw
    from ok1hra_spots import meta, refine, render
    from subnoise.eval.decoder import TileMaker, over_mag
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    pieces = sorted(p for d in a.iq for p in Path(d).glob("*.cf32")
                    if (Path(str(p) + ".ok").exists() or not Path(str(p) + ".part").exists())
                    and (a.keep_held_out or not any(h in p.name for h in HELD_OUT)))
    total = 0
    for cf in pieces:
        out_npz = Path(a.out) / (cf.stem + ".npz")
        if out_npz.exists():
            continue
        mt = meta(Path(str(cf) + ".meta"))
        rate = mt["rate"]
        mm = np.memmap(cf, np.complex64, "r")
        dur = len(mm) / rate
        n_ch = max(1, min(a.chunks, int(dur // a.chunk_s)))
        starts = np.linspace(0, max(0.0, dur - a.chunk_s - WIN_S), n_ch)
        per_chunk = max(1, a.per_piece // n_ch)
        feats, ids, rows = [], [], []
        for s0 in starts:
            i0 = int(s0 * rate)
            seg = np.asarray(mm[i0:i0 + int((a.chunk_s + WIN_S) * rate)])
            P, nfft, hop = spectrogram(seg[:int(a.chunk_s * rate)], rate)
            tx = transmissions(P, nfft, hop, rate)
            cand = []
            for t0, t1, f_off in tx:
                t = max(0.0, t0 - rng.uniform(0, 3))
                while t < t1 and t + WIN_S <= a.chunk_s + WIN_S:
                    cand.append((t, f_off))
                    t += 10.0
            rng.shuffle(cand)
            for t, f_off in cand[:per_chunk]:
                x0 = int(t * rate)
                iq = seg[x0:x0 + int(WIN_S * rate)]
                if len(iq) < int(WIN_S * rate):
                    continue
                x = render(iq, rate, refine(iq, rate, f_off, span=15.0))
                mag = over_mag(dw.to_tile_rate(x, 8000, 700.0), short_win)
                tile = TileMaker(mag, a.input_norm, "mag")(0, mag.shape[0])
                if tile.shape[-2] < 801:
                    continue
                feats.append(tile[..., :801, :].astype(np.float16))
                ids.append(f"{cf.name}:{s0 + t:.1f}:{f_off:.0f}")
                rows.append({"id": ids[-1], "t": mt["start"] + s0 + t, "hz": mt["center"] + f_off})
        if feats:
            n = len(feats)
            np.savez(out_npz, feats=np.stack(feats), key=np.zeros((n, 401), np.float16),
                     key_mask=np.zeros((n, 401), np.float16), has_key=np.zeros(n, bool),
                     targets=np.zeros(0, np.int8), offsets=np.zeros(n + 1, np.int64),
                     snr=np.full(n, np.nan, np.float32), clip_id=np.array(ids), norm=np.array(a.input_norm),
                     kind=np.full(n, 2, np.int8))
            with open(out_npz.with_suffix(".jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        total += len(feats)
        print(f"{cf.name}: {len(feats)} windows ({n_ch} stretches of {a.chunk_s:.0f} s)", flush=True)
    about = Path(a.out) / "ABOUT.md"
    prev = about.read_text() if about.exists() else "# OK1HRA unlabeled windows (distillation pool)\n\n"
    about.write_text(prev + f"- scripts/ok1hra_unlabeled.py --iq {' '.join(a.iq)} --input-norm {a.input_norm} "
                     f"--per-piece {a.per_piece}{' --short-win-ms %g' % a.short_win_ms if a.short_win_ms else ''}: {total} windows added, kind 2 (no text). OK1HRA's recordings: local "
                     f"only.\n")
    print(f"{total} windows")


if __name__ == "__main__":
    main()
