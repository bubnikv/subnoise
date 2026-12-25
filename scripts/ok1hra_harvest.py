"""Harvest call-labelled training windows from OK1HRA's CQ WW IQ with IonoSpotter's tap logs (M3 groundwork).

    python -I scripts/ok1hra_harvest.py --date 2026-11-28 --input-norm window  --out /mnt/data/subnoise/derived/ok1hra_calls_w
    python -I scripts/ok1hra_harvest.py --date 2026-11-28 --input-norm running --out /mnt/data/subnoise/derived/ok1hra_calls_r

Tier 1 (call-only, partial CTC): IonoSpotter's tap logs (the live decoder on the same receiver: every word with
channel, exact Hz, commit time, WPM, SNR, confidence, over breaks) give where and when a call was keyed; a tap word
counts when it equals a call that CW Skimmer (same receiver) or RBN spotted within +-1 kHz and +-5 min. For each such
occurrence (one per channel and call per 30 s) a 12 s window [commit - 10 s, commit + 2 s] (commit times trail the
keying by ~2-6 s: the stitcher's guard and step) at the tap's frequency (refined within +-15 Hz) is rendered as
cw-morse1 renders its clips and turned into the trainer's features. Shards as prep_real_clips (feats, targets =
the call, kind = 1, no key-state truth) plus the tap's text of the over around it for later consensus labelling.
Only pieces of --date: the other day stays held out for the replay and spot-recall evaluations.
Local data (OK1HRA's recordings): local training only, never committed or redistributed.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

WIN_S, LEAD_S = 12.0, 10.0          # lead 10 s: call inside the window 96 % (scan of 6 / 8 / 10 / 12 s)


def read_tap(path: Path, t0: float, t1: float):
    """-> per channel [(t, hz, wpm, snr, conf, word)] ('·' = over break) within [t0, t1]."""
    by = collections.defaultdict(list)
    with open(path, errors="ignore") as f:
        for line in f:
            if not line.startswith("T "):
                continue
            p = line.split()
            t = int(p[2]) / 1e6
            if t < t0 or t > t1:
                continue
            word = line.rsplit("|", 2)[-2].strip()
            by[int(p[3])].append((t, float(p[4]), float(p[5]), float(p[6]), float(p[7]), word))
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", default="2026-11-28", help="pieces of this UTC date (YYYY-MM-DD) only")
    ap.add_argument("--input-norm", choices=["window", "running"], default="window")
    ap.add_argument("--max-per-piece", type=int, default=0, help="limit windows per piece (0: all)")
    ap.add_argument("--lead", type=float, default=LEAD_S, help="seconds of the window before the tap's commit time")
    ap.add_argument("--pieces", nargs="*", default=None, help="only these piece names")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import decode_wav as dw
    from eval_falsetext import CALL_RE
    from ok1hra_spots import IQ, LOGS, meta, read_spots, refine, render
    from subnoise.config import CHARS
    from subnoise.eval.decoder import WIDE, TileMaker
    from subnoise.features import stft_complex
    idx = {c: i for i, c in enumerate(CHARS)}
    day = a.date.replace("-", "")
    pieces = sorted(p for p in IQ.glob("*.cf32") if f"-{day}-" in p.name and (not a.pieces or p.name in a.pieces))
    remote = sorted(LOGS.glob("remote-*.log"))[0]
    rbn = sorted(LOGS.glob("rbn-*.log"))[0]
    os.makedirs(a.out, exist_ok=True)
    total = 0
    # the spot logs once for the date's pieces (RBN: ~18 M lines)
    spans = [meta(Path(str(c) + ".meta")) for c in pieces]
    W0 = min(m["start"] for m in spans) - 300
    W1 = max(m["start"] + m["frames"] / m["rate"] for m in spans) + 300
    all_spots = read_spots(remote, W0, W1, "OK1HRA") + read_spots(rbn, W0, W1)
    print(f"{len(all_spots)} CW Skimmer + RBN spots in the date's window", flush=True)
    for cf in pieces:
        band = cf.name.split("-")[1]
        mt = meta(Path(str(cf) + ".meta"))
        rate, T0 = mt["rate"], mt["start"]
        T1 = T0 + mt["frames"] / rate
        lo_k, hi_k = (mt["center"] - 0.45 * rate) / 1e3, (mt["center"] + 0.45 * rate) / 1e3
        spots = [s for s in all_spots if T0 - 300 <= s["t"] <= T1 + 300 and lo_k - 1 <= s["khz"] <= hi_k + 1]
        by_call = collections.defaultdict(list)
        for s in spots:
            by_call[s["call"]].append(s)
        taps = sorted(LOGS.glob(f"tap-{band}-*.log"))
        mm = np.memmap(cf, np.complex64, "r")
        feats, tg, off, ids, meta_rows, last = [], [], [0], [], [], {}
        for tp in taps:
            if "rtty" in tp.name:
                continue
            for ch, words in read_tap(tp, T0 + a.lead, T1 - (WIN_S - a.lead)).items():
                for k, (t, hz, wpm, snr, conf, w) in enumerate(words):
                    if not CALL_RE.match(w) or w not in by_call:
                        continue
                    if not any(abs(s["khz"] - hz / 1e3) <= 1.0 and abs(s["t"] - t) <= 300 for s in by_call[w]):
                        continue
                    if t - last.get((ch, w), -1e9) < 30:
                        continue
                    a0 = int((t - a.lead - T0) * rate)
                    a1 = a0 + int(WIN_S * rate)
                    if a0 < 0 or a1 > len(mm):
                        continue
                    iq = np.asarray(mm[a0:a1])
                    f_off = hz - mt["center"]
                    x = render(iq, rate, refine(iq, rate, f_off, span=15.0))
                    mag = np.abs(stft_complex(dw.to_tile_rate(x, 8000, 700.0), WIDE)).astype(np.float32)
                    tile = TileMaker(mag, a.input_norm, "mag")(0, mag.shape[0])
                    if tile.shape[-2] < 801:
                        continue
                    tile = tile[..., :801, :]
                    feats.append(tile.astype(np.float16))
                    last[(ch, w)] = t                    # only an accepted window starts the 30 s dedupe
                    tg.extend(idx[c] for c in w)
                    off.append(len(tg))
                    ids.append(f"{cf.name}:{ch}:{t:.1f}")
                    ctx = " ".join(x_[5] for x_ in words if t - a.lead <= x_[0] <= t + (WIN_S - a.lead) + 6)
                    meta_rows.append({"id": ids[-1], "band": band, "hz": hz, "t": t, "call": w, "wpm": wpm, "snr": snr,
                                      "conf": conf, "tap_text": ctx})
                    if a.max_per_piece and len(feats) >= a.max_per_piece:
                        break
                if a.max_per_piece and len(feats) >= a.max_per_piece:
                    break
            if a.max_per_piece and len(feats) >= a.max_per_piece:
                break
        if feats:
            n = len(feats)
            np.savez(Path(a.out) / (cf.stem + ".npz"), feats=np.stack(feats), key=np.zeros((n, 401), np.float16),
                     key_mask=np.zeros((n, 401), np.float16), has_key=np.zeros(n, bool),
                     targets=np.array(tg, np.int8), offsets=np.array(off, np.int64),
                     snr=np.full(n, np.nan, np.float32), clip_id=np.array(ids), norm=np.array(a.input_norm),
                     kind=np.ones(n, np.int8))
            with open(Path(a.out) / (cf.stem + ".jsonl"), "w") as f:
                for r in meta_rows:
                    f.write(json.dumps(r) + "\n")
        total += len(feats)
        print(f"{cf.name}: {len(feats)} call windows ({len(spots)} spots in range)", flush=True)
    (Path(a.out) / "ABOUT.md").write_text(
        f"# OK1HRA call-labelled windows (tier 1)\n\nscripts/ok1hra_harvest.py --date {a.date} --input-norm "
        f"{a.input_norm}: {total} windows, kind 1 (call only: partial CTC). OK1HRA's recordings: local only.\n")
    print(f"{total} windows")


if __name__ == "__main__":
    main()
