"""Decode CW in a real recording with a checkpoint (or e04's ONNX), as the bench decodes its overs.

    python -I scripts/decode_wav.py rec.wav --ckpt checkpoints/run8/best.pt            # strongest signal
    python -I scripts/decode_wav.py rec.wav --ckpt ... --peaks 5                       # list candidate pitches
    python -I scripts/decode_wav.py rec.wav --ckpt ... --pitch 612 --gap-rule silence  # one signal
    python -I scripts/decode_wav.py rec.wav --ckpt ... --pitch 612 --stream            # streaming models

The recording (PCM WAV, any rate, first channel unless --channel) is shifted so the chosen pitch sits at
800 Hz, low-passed and resampled to 3200 Hz (through complex baseband, so nothing folds), and read through the model's own
front end: the 11-bin STFT around 800 Hz, the line bin picked per window (or --fixed-bin), e04's stitcher
(or --stream: one pass, no windows). Prints the text as a live decoder commits it, with the time.
"""
from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from subnoise.eval.decoder import WIDE, Decoder  # noqa: E402
from subnoise.eval.stitch import StitchCfg  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

FS = 3200


def read_wav(path: str, channel: int = 0) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        fs, nch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        x = np.where(x >= 1 << 23, x - (1 << 24), x).astype(np.float32) / (1 << 23)
    else:
        dt = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
        x = np.frombuffer(raw, dt).astype(np.float32)
        x = (x - 128) / 128 if width == 1 else x / float(np.iinfo(dt).max)
    return x.reshape(-1, nch)[:, channel], fs


def spectrum_peaks(x: np.ndarray, fs: int, lo: float, hi: float, k: int) -> list[tuple[float, float]]:
    """The k strongest narrow peaks (Hz, dB over the median) of the averaged power spectrum in [lo, hi]."""
    n = 1 << int(np.ceil(np.log2(fs / 2.0)))                # ~2 Hz resolution
    segs = [x[i:i + n] * np.hanning(n) for i in range(0, len(x) - n + 1, n // 2)] or [np.pad(x, (0, n - len(x)))]
    p = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segs], 0)
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f >= lo) & (f <= hi)
    pb, fb = p[band], f[band]
    med = np.median(pb)
    out = []
    for _ in range(k):
        i = int(np.argmax(pb))
        if pb[i] <= 0:
            break
        out.append((float(fb[i]), float(10 * np.log10(pb[i] / med))))
        pb = pb.copy()
        pb[max(0, i - 15):i + 16] = 0                       # +-30 Hz around a found peak
    return out


def to_tile_rate(x: np.ndarray, fs: int, pitch: float) -> np.ndarray:
    """Real audio at fs -> real 3200 Hz audio with `pitch` moved to 800 Hz: shifted and low-passed (+-700 Hz)
    as complex baseband, resampled, back up to 800 Hz; the band (100-1500 Hz) stays below 1600 Hz."""
    t = np.arange(len(x)) / fs
    z = x * np.exp(-2j * np.pi * (pitch - 800.0) * t)           # pitch -> 800 Hz
    z = z * np.exp(-2j * np.pi * 800.0 * t)                     # 800 Hz -> 0: low-pass around DC
    taps = int(fs / 100) | 1
    h = np.sinc(2 * 700.0 / fs * (np.arange(taps) - taps // 2)) * np.hanning(taps)
    h /= h.sum()
    m = len(z) + taps - 1
    zf = np.fft.ifft(np.fft.fft(z, m) * np.fft.fft(h, m))[taps // 2:taps // 2 + len(z)]
    tn = np.arange(int(len(x) / fs * FS)) / FS
    zr = np.interp(tn, t, zf.real) + 1j * np.interp(tn, t, zf.imag)
    return (2 * (zr * np.exp(2j * np.pi * 800.0 * tn)).real).astype(np.float32)


def load_model(ckpt: str | None, onnx: str | None):
    import torch
    if onnx:
        from subnoise.onnx_io import load_reference_onnx
        return load_reference_onnx(onnx, emulate_qdq=True)
    from subnoise.config import ModelConfig
    from subnoise.model import NarrowConformer
    ck = torch.load(ckpt, map_location="cpu")
    m = NarrowConformer(ModelConfig(**{k: v for k, v in ck.get("cfg", {}).items() if k in ModelConfig.__dataclass_fields__}))
    m.load_state_dict(ck["model"])
    return m


def decode(x, fs, pitch, model, gap_rule="blank", silence_s=0.7, stream=False, fixed_bin=None, device=None):
    """-> [(seconds, text)] for one signal at `pitch`."""
    a = to_tile_rate(x, fs, pitch)
    z = stft_complex(a, WIDE)                                   # [T, 11] complex
    dec = Decoder(model, device=device, stitch=StitchCfg(gap_rule=gap_rule, silence_s=silence_s), stream=stream)
    return dec.decode_timed(z if dec.wants_complex else np.abs(z).astype(np.float32), fixed_bin)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wav")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt")
    src.add_argument("--onnx")
    ap.add_argument("--pitch", type=float, nargs="+", help="signal pitch(es), Hz (default: the strongest peak)")
    ap.add_argument("--peaks", type=int, default=0, help="list this many candidate pitches and exit")
    ap.add_argument("--search", type=float, nargs=2, default=(300.0, 1500.0), metavar=("LO", "HI"))
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--gap-rule", choices=("auto", "blank", "silence"), default="auto",
                    help="auto: silence for models with the key-state head, else blank (e04)")
    ap.add_argument("--silence-s", type=float, default=0.7)
    ap.add_argument("--stream", action="store_true", help="one pass, no windows (stream-ready models)")
    ap.add_argument("--fixed-bin", type=int, default=None, help="line bin 1..9 (5 = the pitch itself)")
    a = ap.parse_args()

    x, fs = read_wav(a.wav, a.channel)
    x = x[int(a.start * fs):int(a.end * fs) if a.end else None]
    peaks = spectrum_peaks(x, fs, *a.search, max(a.peaks, 1))
    if a.peaks:
        for f, db in peaks:
            print(f"{f:8.1f} Hz  {db:5.1f} dB over the median")
        return
    model = load_model(a.ckpt, a.onnx).eval()
    if a.gap_rule == "auto":
        a.gap_rule = "silence" if getattr(getattr(model, "cfg", None), "aux_heads", False) else "blank"
    for pitch in a.pitch or [peaks[0][0]]:
        print(f"== {pitch:.1f} Hz")
        text = ""
        for t, s in decode(x, fs, pitch, model, a.gap_rule, a.silence_s, a.stream, a.fixed_bin):
            print(f"[{int((a.start + t) // 60):02d}:{(a.start + t) % 60:04.1f}] {s}")
            text += s
        print(f"-- {text.strip()}")


if __name__ == "__main__":
    main()
