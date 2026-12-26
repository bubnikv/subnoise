"""Does our model read IonoSpotter's channel frames? (16 ms hop, 250 Hz channelizer, 20-point DFT) vs ours (15 ms).

    python -I scripts/frontend_hop_check.py --model q7_m1b=checkpoints/q7_m1b/best.pt@kernel,onepass --stride 3

cw-morse1 test clips (padded 1 s, as eval_offair --pad 1), decoded by the live decoder from three inputs:
- ours: eval_offair's front end (3200 Hz audio, 256-point STFT, 15 ms hop, 11 bins of 12.5 Hz);
- iono16: an emulation of IonoSpotter's CW channel (decode_cw_v4.h): the tone mixed to 0 Hz, low-passed and resampled
  to 250 Hz complex, a 20-point periodic Hann DFT every 4 samples (16 ms), 11 bins of 12.5 Hz (no channelizer
  prototype filter: a windowed-sinc low-pass instead); the model reads 16 ms frames as its 15 ms ones (every speed
  6.7 % faster), as it would inside IonoSpotter;
- iono15: the same channel on the audio stretched by 16/15 (pitch kept: stretched at baseband), so a frame spans
  15 ms of the original: the channel emulation without the hop mismatch.
iono16 vs iono15 = the cost of the hop; iono15 vs ours = the cost of the channel emulation itself.
Local data (cw-morse1: evaluation only).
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

FS_CH, NDFT, HOP_CH, KEEP = 250.0, 20, 4, 11


def channel_mag(x: np.ndarray, fs: int, pitch: float, stretch: float = 1.0) -> np.ndarray:
    """Real audio -> [frames, 11] magnitudes of IonoSpotter-like channel frames; stretch > 1 slows the audio
    (frames then span 16 / stretch ms of the original)."""
    t = np.arange(len(x)) / fs
    z = x * np.exp(-2j * np.pi * pitch * t)
    taps = int(fs / 25) | 1                                     # ~100 Hz low-pass (the channel's +-62.5 Hz bins)
    h = np.sinc(2 * 100.0 / fs * (np.arange(taps) - taps // 2)) * np.hanning(taps)
    h /= h.sum()
    m = len(z) + taps - 1
    zf = np.fft.ifft(np.fft.fft(z, m) * np.fft.fft(h, m))[taps // 2:taps // 2 + len(z)]
    n_out = int(len(x) / fs * FS_CH * stretch)
    tn = np.arange(n_out) / FS_CH / stretch                     # original time of each 250 Hz output sample
    zc = np.interp(tn, t, zf.real) + 1j * np.interp(tn, t, zf.imag)
    zc = np.pad(zc, (NDFT // 2, NDFT // 2))
    frames = 1 + (len(zc) - NDFT) // HOP_CH
    w = np.hanning(NDFT + 1)[:-1]                               # periodic Hann
    idx = np.arange(NDFT)[None, :] + HOP_CH * np.arange(frames)[:, None]
    k = np.arange(-(KEEP // 2), KEEP // 2 + 1)
    basis = np.exp(-2j * np.pi * np.outer(np.arange(NDFT), k) / NDFT)
    return np.abs((zc[idx] * w) @ basis).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="name=spec as eval_offair (the live decoder: @kernel,onepass)")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="runs/offair/frontend_hop")
    a = ap.parse_args()
    import decode_wav as dw
    from eval_offair import clips, load_models, norm, pad_noise, read_wav
    from subnoise.eval.decoder import WIDE
    from subnoise.eval.score import lev
    from subnoise.features import stft_complex
    (name, dec), = load_models([a.model]).items()
    os.makedirs(a.out, exist_ok=True)
    err, n = collections.Counter(), collections.Counter()
    with open(Path(a.out) / "predictions.jsonl", "w") as fo:
        for i, r in enumerate(clips("test", a.limit, a.stride)):
            x, fs = read_wav(r["wav_bytes"])
            x = pad_noise(x, fs, 1.0, i)
            pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
            pitch = pk[0][0] if pk else 700.0
            mags = {"ours": np.abs(stft_complex(dw.to_tile_rate(x, fs, pitch), WIDE)).astype(np.float32),
                    "iono16": channel_mag(x, fs, pitch), "iono15": channel_mag(x, fs, pitch, 16 / 15)}
            ref = norm(r["text"])
            wpm = r["character_wpm"] or 0
            grp = "all", ("<20 WPM" if wpm < 20 else "20-30 WPM" if wpm < 30 else ">=30 WPM")
            hyp = {}
            for k, m in mags.items():
                hyp[k] = norm(dec.decode_many([m])[0])
                for g in grp:
                    err[(g, k)] += lev(ref, hyp[k])
                    n[(g, k)] += len(ref)
            fo.write(json.dumps({"clip_id": r["clip_id"], "wpm": wpm, "ref": ref, "hyp": hyp}) + "\n")
            if (i + 1) % 200 == 0:
                print(f"{i + 1} clips: " + ", ".join(f"{k} {100 * err[('all', k)] / n[('all', k)]:.2f} %"
                                                     for k in mags), flush=True)
    lines = [f"# Front end: ours vs IonoSpotter-like channel frames ({name}, cw-morse1 test stride {a.stride}, "
             f"padded 1 s)\n", "| group | chars | ours (15 ms) | iono16 (as in IonoSpotter) | iono15 (channel, 15 ms) |",
             "|---|---|---|---|---|"]
    for g in ("all", "<20 WPM", "20-30 WPM", ">=30 WPM"):
        if n[(g, "ours")]:
            lines.append(f"| {g} | {n[(g, 'ours')]} | " + " | ".join(
                f"{100 * err[(g, k)] / n[(g, k)]:.2f} %" for k in ("ours", "iono16", "iono15")) + " |")
    text = "\n".join(lines)
    print(text)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
