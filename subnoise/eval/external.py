"""Adapters that put other CW decoders behind one interface for our benches:

    adapter.decode(audio, fs, pitch=None) -> text

`audio` is real mono audio at `fs` (an off-air clip, a bench over rendered as audio); `pitch` is the tone's audio
frequency when known (found automatically by the caller otherwise). Each adapter reads the audio its own way, as its
project does, and is accepted only after it reproduces that project's own decoder on the same files
(tests/test_external.py, the "validation gate").

Adapters run model files only (ONNX graphs, or tensors loaded with weights_only=True); no third-party Python code is
imported or executed. Front ends are reimplemented from each project's reference code.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..features import NOISE_LEVEL_MIN, NOISE_LEVEL_MIN_RELATIVE_TO_PEAK
from .stitch import FPS, PosteriorStitcher, StitchCfg, StreamState

ROOT = Path(__file__).resolve().parents[2]


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """e04's decode_morse.py resampler (linear interpolation, no anti-alias filter)."""
    if source_rate == target_rate or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    n = int(round(len(audio) * target_rate / source_rate))
    pos = np.arange(n, dtype=np.float64) * source_rate / target_rate
    left = np.floor(pos).astype(np.int64)
    right = np.minimum(left + 1, len(audio) - 1)
    frac = (pos - left).astype(np.float32)
    return (audio[left] * (1.0 - frac) + audio[right] * frac).astype(np.float32)


class DeepCWOnnx:
    """e04's DeepCW ONNX models (model.onnx "standard": 65 bins 400-1200 Hz; model_narrow.onnx: 3 bins) run as
    e04's examples/python/decode_morse.py does: 3200 Hz, the |STFT| bins of the metadata, noise_q90_log1p over each
    window, e04's posterior stitcher (StitchCfg(4, 2, 1) = upstream's defaults).

    mode "native": e04's own front end (linear resampling of the raw audio, no pitch shift);
    mode "tuned": our front end (anti-alias low-pass, the given pitch moved to 800 Hz, the centre of both models'
    bands), as scripts/decode_wav.py reads audio for our models."""

    def __init__(self, onnx_path: str | Path, mode: str = "native", stitch: StitchCfg | None = None, threads: int = 2):
        import onnxruntime as ort
        onnx_path = Path(onnx_path)
        self.meta = json.loads(Path(str(onnx_path) + ".json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        self.mode = mode
        self.stitch = stitch or StitchCfg(left_s=4.0, guard_s=2.0, step_s=1.0)
        m = self.meta
        self.fs, self.n, self.hop = int(m["sample_rate"]), int(m["fft_length"]), int(m["hop_length"])
        bin_hz = self.fs / self.n
        self.b0 = int(math.ceil(m["spectrogram_min_freq_hz"] / bin_hz))
        self.b1 = int(math.floor(m["spectrogram_max_freq_hz"] / bin_hz)) + 1
        assert self.b1 - self.b0 == int(m["spectrogram_frequency_bins"])
        self.q = float(m.get("noise_level_quantile", 0.9))
        win = np.hanning(self.n + 1)[:-1]
        k = np.arange(self.b0, self.b1)
        self.basis = (win[:, None] * np.exp(-2j * np.pi * np.outer(np.arange(self.n), k) / self.n)).astype(np.complex64)

    def _spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """decode_morse.audio_to_spectrogram without the normalisation: [frames, bins] magnitudes."""
        pad = self.n // 2
        x = np.pad(audio.astype(np.float32), (pad, pad), mode="reflect") if len(audio) > pad else \
            np.pad(audio.astype(np.float32), (pad, pad))
        frames = 1 + (len(x) - self.n) // self.hop
        idx = np.arange(self.n)[None, :] + self.hop * np.arange(frames)[:, None]
        return np.abs(x[idx] @ self.basis).astype(np.float32)

    def _normalize(self, spec: np.ndarray) -> np.ndarray:
        flat = np.sort(spec.reshape(-1))
        r = math.sqrt(-2.0 * math.log(1.0 - self.q))
        noise = max(float(flat[math.floor(self.q * (len(flat) - 1))]) / r, float(flat[-1]) * NOISE_LEVEL_MIN_RELATIVE_TO_PEAK,
                    NOISE_LEVEL_MIN)
        return np.log1p(spec / np.float32(noise)).astype(np.float32)

    def prepare(self, audio: np.ndarray, fs: int, pitch: float | None) -> np.ndarray:
        if self.mode == "native":
            return resample_linear(audio, fs, self.fs)
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import decode_wav as dw
        return dw.to_tile_rate(audio, fs, pitch if pitch else 800.0)

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        a = self.prepare(audio, fs, pitch)
        state = StreamState(len(a), self.stitch)
        name_in, name_out = self.meta["onnx_input_name"], self.meta["onnx_output_name"]
        while not state.done:
            start, end, final = state.next_window()
            seg = a[start * self.hop * 2:end]                     # output frames are 2 hops
            spec = self._normalize(self._spectrogram(seg))[None, None]
            logits = self.session.run([name_out], {name_in: spec})[0][0]
            state.feed(start, logits, final)
        return state.st.transcript


def make(spec: str):
    """'deepcw:<onnx path>[:native|tuned][:L,G,S]' -> an adapter."""
    kind, _, rest = spec.partition(":")
    if kind != "deepcw":
        raise ValueError(f"unknown adapter {kind}")
    parts = rest.split(":")
    path, mode = parts[0], (parts[1] if len(parts) > 1 and parts[1] else "native")
    stitch = StitchCfg(*map(float, parts[2].split(","))) if len(parts) > 2 else None
    return DeepCWOnnx(path, mode, stitch)
