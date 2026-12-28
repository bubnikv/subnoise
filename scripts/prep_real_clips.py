"""Precompute training windows from cw-morse1's reviewed train clips (Stage A, docs/REAL_DATA_TRAINING.md).

    python -I scripts/prep_real_clips.py --split train --copies 2 --out /mnt/data/subnoise/derived/cwm1_train_w12

Each accepted clip (verified, non-empty text in our alphabet, at most --max-s long) is placed into a 12 s window:
- the padding is noise shaped like the clip's own noise (the spectrum of its quietest 20 % of 20 ms frames), so
  the receiver filter's band and level continue across the clip edges (white padding would be much quieter near the
  tone than the clip's own filtered noise and mark the clip's start with a level step);
- the clip's lead is uniform in [0.05, room] s, or (--edge-prob) the clip sits at the window's start or end
  (0-30 ms), as the simulator's --edge-prob does;
- the window goes through decode_wav's front end at the clip's tone (dataset tone_hz, else the strongest peak in
  400-1000 Hz): moved to 800 Hz, 3200 Hz, the 11-bin STFT, the narrow model's [801, 3] window-normalised tile;
- labels: the clip text normalised to our 41 characters + space (subnoise.config.CHARS; prosigns dropped as in
  eval_offair.norm), and the key-down share per 30 ms output frame from the measured marks (has_key False without).

Output: shards of NumPy arrays (feats float16 [N, 801, 3], key float16 [N, 401], has_key, targets int8
concatenated + offsets, snr, clip ids). Mixed licences (cw-morse1 terms): local training only, never committed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import io
import sqlite3
import sys
import wave
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import decode_wav as dw  # noqa: E402
from eval_offair import norm  # noqa: E402
from subnoise.config import CHARS  # noqa: E402
from subnoise.eval.decoder import WIDE, TileMaker, over_mag  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

CW = Path("/mnt/data/subnoise/cw-morse1")
FS = 8000
WIN_S = 12.0
N_IN, N_OUT = 801, 401           # input frames (hop 48 at 3200 Hz) and output frames (stride 2: 30 ms)
IDX = {c: i for i, c in enumerate(CHARS)}
MORSE_LEN = {c: len(m) for c, m in {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.",
             "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---",
             "P": ".--.", "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--",
             "X": "-..-", "Y": "-.--", "Z": "--.."}.items()}


def norm_prosigns(text: str):
    """(--prosigns pairs) The reviewed text with each prosign tag (<AR>, <BT>, <SK>, ...) written as its letters,
    in place (as DeepCW prints them), and for every letter of a tag after its first: (index of that character in
    the label, number of the tag's symbol among the text's symbols, the element count before the junction). The
    label otherwise as eval_offair.norm. Symbols: the text's characters and tags in order, as the annotation
    database's symbol_index."""
    import re
    out, joins, sym = [], [], 0
    for tok in re.findall(r"<[A-Za-z]+>|\s+|.", (text or "").upper()):
        if tok.isspace():
            if out and out[-1] != " ":
                out.append(" ")
            continue
        if tok.startswith("<") and len(tok) > 2:
            letters = tok[1:-1]
            elems = 0
            for j, ch in enumerate(letters):
                if j > 0:
                    joins.append((len(out), sym, elems))
                out.append(ch)
                elems += MORSE_LEN.get(ch, 0)
            sym += 1
            continue
        if tok in IDX and tok != " ":
            out.append(tok)
            sym += 1
    label = "".join(out).strip()
    lead_sp = len("".join(out)) - len("".join(out).lstrip())
    return label, [(i - lead_sp, sy, e) for i, sy, e in joins]


def shaped_noise(x: np.ndarray, n: int, rng) -> np.ndarray:
    """n samples of Gaussian noise with the power spectrum of the clip's quietest 20 % of 20 ms frames."""
    fl = FS // 50
    fr = x[: len(x) // fl * fl].reshape(-1, fl)
    if len(fr) == 0:
        return rng.normal(0, 1e-3, n).astype(np.float32)
    e = (fr ** 2).mean(1)
    quiet = fr[e <= np.percentile(e, 20)]
    psd = (np.abs(np.fft.rfft(quiet * np.hanning(fl), axis=1)) ** 2).mean(0) / (np.hanning(fl) ** 2).sum()
    W = np.fft.rfft(rng.normal(size=n))
    f_src = np.linspace(0, 1, len(psd))
    gain = np.sqrt(np.interp(np.linspace(0, 1, len(W)), f_src, psd))
    y = np.fft.irfft(W * gain, n)
    return y.astype(np.float32)


def window(x: np.ndarray, rng, edge_prob: float, min_pad_s: float = 0.0) -> tuple[np.ndarray, int]:
    """The clip placed in a 12 s window of its own shaped noise. min_pad_s > 0 (--min-pad-dits): at least that much
    padding on both sides (edge_prob is then ignored), so a decoder trained under the simulator's truncation rule
    sees the clip's first and last words as complete."""
    n = int(WIN_S * FS)
    room = n - len(x)
    if min_pad_s > 0:
        p = int(np.ceil(min_pad_s * FS))
        lead = int(rng.uniform(p, max(p + 1, room - p)))
    elif rng.random() < edge_prob:
        lead = int(rng.uniform(0, 0.03) * FS) if rng.random() < 0.5 else room - int(rng.uniform(0, 0.03) * FS)
    else:
        lead = int(rng.uniform(0.05 * FS, max(0.05 * FS + 1, room - 0.15 * FS)))
    lead = int(np.clip(lead, 0, room))
    y = shaped_noise(x, n, rng)
    y[lead:lead + len(x)] = x
    return y, lead


FRAME_S = 2 * 48 / 3200          # output frame t covers [t FRAME_S - FRAME_S / 2, t FRAME_S + FRAME_S / 2): csim's grid


def key_share(marks, lead_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(key-down share of each output frame, mask) from (start_us, end_us) marks relative to the clip start, on the
    simulator's grid (render_scene: frame t centred on t x 30 ms). Mask 0 on frames holding a mark edge: hand
    marks are not exact to a frame there (CODEX follow-up: one window-wide mask, and a 12 s / 401 grid)."""
    k = np.zeros(N_OUT, np.float32)
    mask = np.ones(N_OUT, np.float32)
    h = FRAME_S / 2
    for s_us, e_us in marks:
        a, b = lead_s + s_us * 1e-6, lead_s + e_us * 1e-6
        i0, i1 = int(np.floor((a + h) / FRAME_S)), int(np.floor((b + h) / FRAME_S))
        for i in range(max(0, i0), min(N_OUT, i1 + 1)):
            lo, hi = i * FRAME_S - h, i * FRAME_S + h
            k[i] += max(0.0, min(b, hi) - max(a, lo)) / FRAME_S
        for e in (i0, i1):
            if 0 <= e < N_OUT:
                mask[e] = 0.0
    return np.clip(k, 0, 1), mask


def process(job):
    path, copies, max_s, edge_prob, out, seed, aug, feat_norm, min_pad_dits, prosigns, short_win = job
    import pyarrow.parquet as pq
    db = sqlite3.connect(f"file:{CW / 'annotations.sqlite'}?mode=ro", uri=True)
    cols = ["clip_id", "text", "verified", "wav_bytes", "snr_250hz_db", "tone_hz", "dit_ms", "character_wpm"]
    feats, keys, kmasks, has, tg, off, snrs, nominal, ids = [], [], [], [], [], [0], [], [], []
    jn, jfr, joff = [], [], [0]       # --prosigns pairs: joined characters (label index, output frame or -1)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=cols):
        for r in batch.to_pylist():
            joins = []
            if prosigns:
                t, joins = norm_prosigns(r["text"])
            else:
                t = norm(r["text"])
            if not r["verified"] or not t:
                continue
            with wave.open(io.BytesIO(r["wav_bytes"])) as w:
                fs, ch = w.getframerate(), w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
            x = x.reshape(-1, ch)[:, 0]
            if fs != FS or len(x) > max_s * FS or len(x) < 0.2 * FS:
                continue
            row = db.execute("select id from clips where clip_id=?", (r["clip_id"],)).fetchone()
            rows_ = db.execute("select symbol_index, start_us, end_us from marks where clip=? order by "
                               "symbol_index, mark_index", (row[0],)).fetchall() if row else []
            marks = [(a, b) for _, a, b in rows_]
            symbols = []                                    # per symbol (character or prosign) its marks
            for si, a, b in rows_:
                if not symbols or symbols[-1][0] != si:
                    symbols.append((si, []))
                symbols[-1][1].append((a, b))
            symbols = [m_ for _, m_ in symbols]
            if aug and (not marks or r["snr_250hz_db"] is None or r["snr_250hz_db"] < aug["min_snr"]):
                continue                                    # channel augmentation needs a strong, marked donor
            min_pad_s = 0.0
            if min_pad_dits > 0:     # the clip's dit (annotated, else from its speed, else 12 WPM)
                dit_s = (r["dit_ms"] / 1000.0 if r["dit_ms"] else
                         1.2 / r["character_wpm"] if r["character_wpm"] else 0.1)
                min_pad_s = min_pad_dits * dit_s
                if len(x) + 2 * min_pad_s * FS > WIN_S * FS:
                    continue                                # too long for the padding
            tone = r["tone_hz"]
            if not tone or not 300 < tone < 1500:
                pk = dw.spectrum_peaks(x, FS, 400, 1000, 1)
                tone = pk[0][0] if pk else 700.0
            for c in range(copies):
                rng = np.random.default_rng([seed, zlib.crc32(r["clip_id"].encode()), c])
                y, lead = window(x, rng, edge_prob, min_pad_s)
                snr_out = r["snr_250hz_db"]
                target = np.nan
                if aug:                                     # real fist, simulated channel and noise (Stage A3)
                    from eval_faded_real import render as fade_render
                    from subnoise.sim.channel import random_channel
                    mk = [(lead / FS + a_ * 1e-6, lead / FS + b_ * 1e-6) for a_, b_ in marks]
                    target = float(rng.uniform(*aug["snr"]))
                    o = fade_render(y, tone, mk, random_channel(rng), target, rng)
                    if o is None:
                        continue
                    y, snr_out = o
                mag = over_mag(dw.to_tile_rate(y, FS, tone), short_win)
                tile = TileMaker(mag, feat_norm, "mag")(0, mag.shape[0])     # [801, 3], running [2 (3), 801, 3]
                if tile.shape[-2:] != (N_IN, 3):
                    continue
                feats.append(tile.astype(np.float16))
                ks, km = key_share(marks, lead / FS)
                for ci, sy, el in joins:   # the junction inside a prosign: between its marks el - 1 and el
                    fr = -1
                    if sy < len(symbols) and 0 < el < len(symbols[sy]):
                        t_s = lead / FS + 0.5 * (symbols[sy][el - 1][1] + symbols[sy][el][0]) * 1e-6
                        fr = int(np.floor((t_s + FRAME_S / 2) / FRAME_S))
                    jn.append(ci)
                    jfr.append(fr if 0 <= fr < N_OUT else -1)
                joff.append(len(jn))
                keys.append(ks.astype(np.float16))
                kmasks.append(km.astype(np.float16))
                has.append(bool(marks))
                tg.extend(IDX[ch_] for ch_ in t)
                off.append(len(tg))
                snrs.append(np.float32(snr_out if snr_out is not None else np.nan))   # measured (A3: after the channel)
                nominal.append(np.float32(target))                                    # A3: the requested SNR
                ids.append(r["clip_id"])
    name = Path(out) / (Path(path).stem + ".npz")
    if feats:
        extra = {}
        if prosigns:
            extra = dict(joined=np.array(jn, np.int32), joined_frame=np.array(jfr, np.int32),
                         joined_off=np.array(joff, np.int64))
        np.savez(name, **extra, feats=np.stack(feats), key=np.stack(keys), key_mask=np.stack(kmasks), has_key=np.array(has),
                 snr_nominal=np.array(nominal),
                 targets=np.array(tg, np.int8), offsets=np.array(off, np.int64), snr=np.array(snrs),
                 clip_id=np.array(ids), norm=np.array(feat_norm))
    return Path(path).name, len(feats)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="train")
    ap.add_argument("--copies", type=int, default=2, help="windows per clip (different placement and padding)")
    ap.add_argument("--max-s", type=float, default=11.5)
    ap.add_argument("--edge-prob", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0, help="first N parquet files only (tests)")
    ap.add_argument("--input-norm", choices=["window", "running"], default="window",
                    help="the model's input normalisation (running: [2, 801, 3], the window's own stream from its "
                         "start); recorded in each shard and checked by train.py")
    ap.add_argument("--channel-aug", action="store_true",
                    help="Stage A3: strong marked clips only, the signal separated with its marks, passed through a "
                         "random simulated channel (subnoise.sim.channel.random_channel) and noise shaped like the "
                         "clip's own added to a random SNR (eval_faded_real.render); labels unchanged")
    ap.add_argument("--aug-snr", type=float, nargs=2, default=[-3.0, 15.0], help="--channel-aug: SNR range, 250 Hz")
    ap.add_argument("--aug-min-snr", type=float, default=15.0, help="--channel-aug: donors at least this strong")
    ap.add_argument("--prosigns", choices=("drop", "pairs"), default="drop",
                    help="reviewed prosign tags (<AR>, <BT>, ...): drop (as before) or pairs: written as their letters "
                         "(AR, BT: as DeepCW prints them), and each join stored (joined / joined_frame / joined_off: "
                         "the label index of the letter that follows without a letter gap, its output frame)")
    ap.add_argument("--min-pad-dits", type=float, default=0.0,
                    help="> 0: at least this many of the clip's dits of padding on both sides (no edge placement): "
                         "complete first / last words under the simulator's truncation rule (train.py --trunc-rule)")
    ap.add_argument("--short-win-ms", type=float, default=0.0,
                    help="> 0 (--input-norm running): + the multi-resolution channel (train.py --short-win-ms)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(str(CW / "clips" / a.split / "*.parquet")))
    files = files[:a.limit] if a.limit else files
    aug = {"snr": a.aug_snr, "min_snr": a.aug_min_snr} if a.channel_aug else None
    jobs = [(f, a.copies, a.max_s, a.edge_prob, a.out, a.seed, aug, a.input_norm, a.min_pad_dits,
             a.prosigns == "pairs", int(round(a.short_win_ms * 1e-3 * 3200))) for f in files]
    total = 0
    with Pool(a.workers) as pool:
        for name, n in pool.imap_unordered(process, jobs):
            total += n
            print(f"{name}: {n} windows (total {total})", flush=True)
    (Path(a.out) / "ABOUT.md").write_text(
        f"# cw-morse1 {a.split} clips as 12 s training windows\n\nscripts/prep_real_clips.py --split {a.split} "
        f"--copies {a.copies} --max-s {a.max_s} --edge-prob {a.edge_prob} --seed {a.seed}"
        f"{' --min-pad-dits %g' % a.min_pad_dits if a.min_pad_dits else ''}"
        f"{' --prosigns pairs' if a.prosigns == 'pairs' else ''}"
        f"{' --short-win-ms %g' % a.short_win_ms if a.short_win_ms else ''}"
        f"{' --channel-aug --aug-snr %g %g --aug-min-snr %g' % (*a.aug_snr, a.aug_min_snr) if a.channel_aug else ''}"
        f"; {total} windows.\n"
        "Derived from parsimo2010/cw-morse1 (owner-authorised for training/evaluating CW receivers; CC0; CC BY 4.0 "
        "KC2LRC, credit Sam Rose). Local training only; do not redistribute.\n")


if __name__ == "__main__":
    main()
