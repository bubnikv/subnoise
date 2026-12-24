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
    """e04's DeepCW ONNX models. v1 (deepcw-engine 8e264d2, "normalization": "log1p", one frame per 15 ms): as v1's
    decode_morse.py, one window over the whole clip, log1p of the raw |STFT|, greedy CTC; e04's reference accepts
    5-20 s only, so a shorter clip is padded with digital silence to 5 s and a longer one split into equal windows
    of at most 20 s (our extension). v2 models (model.onnx "standard": 65 bins 400-1200 Hz; model_narrow.onnx: 3 bins) run as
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
        self.v1 = m.get("normalization") == "log1p"
        self.chars = list(m["chars"])
        self.blank = int(m["blank_index"])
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

    def _decode_v1(self, a: np.ndarray) -> str:
        name_in, name_out = self.meta["onnx_input_name"], self.meta["onnx_output_name"]
        lo, hi = 5 * self.fs, 20 * self.fs
        if len(a) < lo:
            a = np.concatenate([a, np.zeros(lo - len(a), np.float32)])
        k = max(1, math.ceil(len(a) / hi))
        texts = []
        for seg in np.array_split(a, k):
            spec = np.log1p(self._spectrogram(seg)).astype(np.float32)[None, None]
            best = self.session.run([name_out], {name_in: spec})[0][0].argmax(-1)
            out, prev = [], None
            for i in best:                                   # v1's greedy_ctc_decode
                i = int(i)
                if i == self.blank:
                    prev = None
                    continue
                if i != prev:
                    out.append(self.chars[i])
                prev = i
            texts.append("".join(out))
        return " ".join(texts)

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        a = self.prepare(audio, fs, pitch)
        if self.v1:
            return self._decode_v1(a)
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
    """'deepcw:<onnx>[:native|tuned][:L,G,S]' (engine reference) | 'deepcwapp:<onnx>[:width][:pitch]' (the web
    app's normal mode) -> an adapter."""
    kind, _, rest = spec.partition(":")
    if kind == "cwnet":
        parts = rest.split(":")
        return CWNetV1(parts[0] or "/mnt/data/subnoise/models/cwnet-v1/deploy",
                       parts[1] if len(parts) > 1 and parts[1] else "int8")
    if kind == "morseformer":
        parts = rest.split(":")
        path = parts[0] or "/mnt/data/subnoise/models/morseformer/rnnt_phase11b.pt"
        return MorseformerRnnt(path, parts[1] if len(parts) > 1 and parts[1] else "live")
    if kind == "deepfist":
        parts = rest.split(":")
        path = parts[0] or "/mnt/data/subnoise/models/deepfist-exp27/deepfist.onnx"
        return DeepFistOnnx(path, parts[1] if len(parts) > 1 and parts[1] else "live")
    if kind == "cwformer":
        return CWformerWeb(rest) if rest else CWformerWeb()
    if kind == "deepcwapp":
        parts = rest.split(":")
        return DeepCWApp(parts[0], float(parts[1]) if len(parts) > 1 and parts[1] else 800.0,
                         use_pitch=len(parts) > 2 and parts[2] == "pitch")
    if kind != "deepcw":
        raise ValueError(f"unknown adapter {kind}")
    parts = rest.split(":")
    path, mode = parts[0], (parts[1] if len(parts) > 1 and parts[1] else "native")
    stitch = StitchCfg(*map(float, parts[2].split(","))) if len(parts) > 2 else None
    return DeepCWOnnx(path, mode, stitch)


# ---- e04's web app (deepcw.cc), a close port of its decode path -------------------------------------------------
# Pinned: github.com/e04/web-deep-cw-decoder 90297025c32b7f9091ae1f6c8b7902e46ac119c1 (2026-12-13, MIT):
# src/const.ts, src/stft.ts, src/utils/spectrogramUtils.ts, src/utils/textDecoder.ts,
# src/workers/inferenceWorker.ts (handleRunInference), src/hooks/useStreamingDecode.ts.
APP_FS = 9600
APP_FFT, APP_HOP, APP_DETECT_HOP = 768, 144, 192
APP_BIN_HZ = APP_FS / APP_FFT                                   # 12.5 Hz
APP_START_BIN = math.ceil(400 / APP_BIN_HZ)                     # DECODABLE_MIN_FREQ_HZ
APP_END_BIN = math.floor(1200 / APP_BIN_HZ) + 1                 # DECODABLE_MAX_FREQ_HZ
APP_CENTER_BIN = round((APP_START_BIN + APP_END_BIN - 1) / 2)   # bin 64 = 800 Hz


def resample_fft(audio: np.ndarray, fs: int, target: int) -> np.ndarray:
    """Band-limited resampling (the app gets 9600 Hz audio from the browser's AudioContext resampler)."""
    if fs == target:
        return audio.astype(np.float32)
    n = int(round(len(audio) * target / fs))
    X = np.fft.rfft(audio.astype(np.float64))
    m = n // 2 + 1
    Y = np.zeros(m, complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n) * (n / len(audio))).astype(np.float32)


def _app_frames(x: np.ndarray, hop: int) -> np.ndarray:
    """stft.ts STFT.forEachSpectrum: frames at i = 0, hop, ... while i + 768 <= len; periodic Hann; full complex."""
    if len(x) < APP_FFT:
        return np.zeros((0, APP_FFT // 2 + 1), np.complex64)
    win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(APP_FFT) / APP_FFT))
    idx = np.arange(APP_FFT)[None, :] + hop * np.arange((len(x) - APP_FFT) // hop + 1)[:, None]
    return np.fft.rfft(x[idx] * win, axis=1)


def _app_center_pad(a: np.ndarray) -> np.ndarray | None:
    p = APP_FFT // 2
    if len(a) <= p + 1:
        return None
    return np.concatenate([a[p:0:-1], a, a[-2:-2 - p:-1]])      # spectrogramUtils.centerPad (reflect)


def _app_noise_log1p(spec: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    s = np.sort((spec if source is None else source).reshape(-1))
    if s.size == 0:
        return spec
    noise = max(float(s[math.floor(0.9 * (s.size - 1))]) / math.sqrt(-2 * math.log(0.1)), float(s[-1]) * 1e-3, 1e-5)
    return np.log1p(spec / np.float32(noise)).astype(np.float32)


def app_estimate_cw_bin_snr(x: np.ndarray, min_hz: float, max_hz: float):
    """spectrogramUtils.estimateCwBinSnr: per bin the 90th-percentile power over time against the band's median
    power (dB); bins 18 dB under a neighbour within 150 Hz are sidebands (0 dB)."""
    P = np.abs(_app_frames(x, APP_DETECT_HOP)) ** 2
    if len(P) == 0:
        return None
    lo, hi = max(0, math.ceil(max(0, min_hz) / APP_BIN_HZ)), min(APP_FFT // 2, math.floor(min(APP_FS / 2, max_hz) / APP_BIN_HZ))
    pw = P[:, lo:hi + 1].T.astype(np.float32)                   # [bins, time]
    noise = max(float(np.sort(pw.reshape(-1))[pw.size // 2]), 1e-12)
    on = np.sort(pw, axis=1)[:, math.floor(0.9 * (pw.shape[1] - 1))]
    snr = 10 * np.log10(np.maximum(on, 1e-12) / noise)
    mb = round(150 / APP_BIN_HZ)
    masked = snr.copy()
    for i in range(len(snr)):
        if np.any(snr[max(0, i - mb):min(len(snr), i + mb + 1)] - snr[i] > 18):
            masked[i] = 0
    return (lo + np.arange(len(snr))) * APP_BIN_HZ, masked


class DeepCWApp:
    """e04's web app in "normal" mode: the standard (65-bin) model on the audio at 9600 Hz; the decode frequency is
    where the user clicks (here: the strongest bin of the app's own estimateCwBinSnr in its 100-1500 Hz display,
    or the given pitch), the BANDWIDTH a filter_width of 100/150/250/500/800 Hz (default 800): the bins within
    +-width/2 of it moved to 800 Hz, the rest zero, the noise level from the kept bins (audioToShiftedSpectrogram-
    Tensor). The transcript is the app's streaming decode (useStreamingDecode): every second the first <= 30 s of
    pending audio are decoded and cut at the latest model word space between 2 s and 1.25 s before the end; the
    pending rest at the end of the audio is appended as the app shows it."""

    def __init__(self, onnx_path: str | Path, filter_width: float = 800.0, use_pitch: bool = False, threads: int = 2):
        import onnxruntime as ort
        meta = json.loads(Path(str(onnx_path) + ".json").read_text())
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        self.chars, self.blank = list(meta["chars"]), int(meta["blank_index"])
        self.space = self.chars.index(" ")
        self.width, self.use_pitch = filter_width, use_pitch

    def _spectrogram(self, a: np.ndarray, target: float) -> np.ndarray | None:
        pa = _app_center_pad(a)
        if pa is None:
            return None
        F = np.abs(_app_frames(pa, APP_HOP)).astype(np.float32)
        tb, hw = round(target / APP_BIN_HZ), math.ceil(self.width / 2 / APP_BIN_HZ)
        nb, dc = APP_END_BIN - APP_START_BIN, APP_CENTER_BIN - APP_START_BIN
        out = np.zeros((len(F), nb), np.float32)
        for d in range(-hw, hw + 1):
            s, t = tb + d, dc + d
            if 0 <= s < F.shape[1] and 0 <= t < nb:
                out[:, t] = F[:, s]
        d0, d1 = max(0, dc - hw), min(nb, dc + hw + 1)
        return _app_noise_log1p(out, out[:, d0:d1])

    def _detailed(self, a: np.ndarray, target: float):
        """runInferenceDetailed -> (plainText chars, characterSpans [(char, start, end)], wordSpaceSpans)."""
        spec = self._spectrogram(a, target)
        if spec is None:
            return [], []
        idx = self.session.run(None, {self.session.get_inputs()[0].name: spec[None, None]})[0][0].argmax(-1)
        spans, prev, active = [], None, -1
        for f, i in enumerate(idx):                              # textDecoder.getCharacterSpans
            i = int(i)
            if i == self.blank:
                prev, active = None, -1
                continue
            if i == prev:
                if active >= 0:
                    spans[active][2] = f
                continue
            prev = i
            spans.append([self.chars[i], f, f])
            active = len(spans) - 1
        ws, start = [], -1                                       # textDecoder.getWordSpaceSpans
        for f, i in enumerate(idx):
            if i == self.space:
                start = f if start < 0 else start
            elif start >= 0:
                ws.append((start, f - 1))
                start = -1
        if start >= 0:
            ws.append((start, len(idx) - 1))
        return spans, ws

    @staticmethod
    def _norm(spans) -> str:                                     # normalizeDetailedResult (text only)
        return " ".join("".join(c for c, _, _ in spans).split())

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        x = resample_fft(audio, fs, APP_FS)
        if self.use_pitch and pitch:
            target = pitch
        else:
            est = app_estimate_cw_bin_snr(x, 100, 1500)
            target = float(est[0][int(np.argmax(est[1]))]) if est is not None else 800.0
        MAXSEG, GUARD, MINPEND, MINCONF = 30 * APP_FS, int(1.25 * APP_FS), 2 * APP_FS, 2 * APP_FS
        segments, pending_start, t, pending_text = [], 0, 0, ""
        step = APP_FS                                            # an analysis at most once a second
        while True:
            t = min(len(x), t + step)
            pend = x[pending_start:t]
            final = t >= len(x)
            if len(pend) >= MINPEND:
                L = min(len(pend), MAXSEG)
                spans, ws = self._detailed(pend[:L], target)
                pending_text = self._norm(spans)

                def split(allow_end):
                    mx = L if allow_end else max(MINCONF, L - GUARD)
                    for s0, s1 in reversed(ws):                  # getConfirmedSplitPoint
                        smp = round((s0 + s1) / 2 * APP_HOP * 2)
                        if MINCONF <= smp <= mx:
                            return smp, s1
                    return None
                sp = split(False) or (split(True) if len(pend) >= MAXSEG else None)
                conf = sp[0] if sp else (MAXSEG if len(pend) >= MAXSEG else None)
                if conf is not None and conf >= MINCONF:
                    if sp:
                        seg = self._norm([s for s in spans if s[2] <= sp[1]])
                    else:
                        seg = self._norm(self._detailed(pend[:conf], target)[0])
                    if seg:
                        segments.append(seg)
                    pending_start += conf
                    pending_text = ""
                    if not final:
                        continue
                    pend = x[pending_start:t]
                    pending_text = self._norm(self._detailed(pend, target)[0]) if len(pend) > APP_FFT // 2 + 1 else ""
            elif final:
                pending_text = self._norm(self._detailed(pend, target)[0]) if len(pend) > APP_FFT // 2 + 1 else ""
            if final:
                break
        return " ".join(s for s in segments + [pending_text] if s)


# ---- CWformer (parsimo2010) web receiver: the int8 streaming ONNX driven as web/receiver.mjs does ----------------
# Pinned: github.com/parsimo2010/CWformer master 69847598b2dd9b40a7a308636c61131979e59842 (web/int8.onnx,
# web/receiver.json, web/initial.bin, web/receiver.mjs, web/app.mjs: 8 kHz audio in 960-sample blocks), MIT.
class CWformerWeb:
    """The browser receiver of CWformer: the whole front end (mel + carrier encoder) and the causal conformer are in
    int8.onnx, which takes a 1392-sample window (960 new + 432 carried) and the stream state, returns 6 score frames
    and the next state. Greedy CTC as Receiver.feed: blank = token 0; a frame's best token is emitted when it
    differs from the previous frame's best; leading whitespace is skipped; at the end 2816 zero samples close the
    last windows."""

    def __init__(self, web_dir: str | Path = "/mnt/data/subnoise/models/cwformer-master/web", threads: int = 2):
        import onnxruntime as ort
        web_dir = Path(web_dir)
        cfg = json.loads((web_dir / "receiver.json").read_text())
        self.tokens = cfg["tokens"]
        raw = np.frombuffer((web_dir / "initial.bin").read_bytes(), np.float32)
        self.initial, off = {}, 0
        for name, dims in cfg["state"].items():
            n = int(np.prod(dims))
            self.initial[name] = raw[off:off + n].reshape(dims).copy()
            off += n
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(web_dir / "int8.onnx"), opt, providers=["CPUExecutionProvider"])
        self.outputs = [o.name for o in self.session.get_outputs()]

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        x = resample_fft(audio, fs, 8000) if fs != 8000 else audio.astype(np.float32)
        state = {k: v.copy() for k, v in self.initial.items()}
        buffer = np.zeros(576, np.float32)      # 160 ms startup minus 12 seeded hops plus half the centred FFT
        leading, last, out = True, 0, []
        blocks = [x[i:i + 960] for i in range(0, len(x), 960)] or [np.zeros(0, np.float32)]
        for bi, blk in enumerate(blocks):
            final = bi == len(blocks) - 1
            data = np.concatenate([buffer, blk, np.zeros(2816 if final else 0, np.float32)])
            start = 0
            while len(data) - start >= (512 if final else 1392):
                window = np.zeros(1392, np.float32)
                seg = data[start:start + 1392]
                window[:len(seg)] = seg
                res = self.session.run(self.outputs, {**state, "audio": window})
                res = dict(zip(self.outputs, res))
                state = {k: res["next_" + k] for k in state}
                scores = res["scores"].reshape(-1, len(self.tokens))
                frames = min(6, (len(data) - start - 512) // 160 + 1)
                for t in range(frames):
                    best = int(np.argmax(scores[t]))
                    if best and best != last and (not leading or self.tokens[best].strip()):
                        out.append(self.tokens[best])
                        leading = False
                    last = best
                start += 960
            buffer = data[start:]
        return "".join(out)


# ---- DeepFist (n9bc): its ONNX model with its own conditioner, squelch, despike and decode loops ------------------
# Pinned: github.com/n9bc/DeepFist release exp27_bt-champion, commit 930bd3cea7d9bf19fd45413acc9064b54c722871
# (deepfist.onnx; deepfist/features/{conditioner,spectrogram}.py, deepfist/model/decode.py, tools/squelch.py,
# tools/despike.py, scripts/tci_decode.py, tools/eval_real_session.py), GPL-3.0-or-later. scipy routines are
# reimplemented in numpy (lfilter of the 1-pole cascade, signal.stft, ndimage median/maximum filters).
DF_SR = 3200


def _reflect_windows(a: np.ndarray, size: int) -> np.ndarray:
    h = size // 2
    p = np.pad(a, (h, h), mode="symmetric")                    # scipy.ndimage mode="reflect"
    return np.lib.stride_tricks.sliding_window_view(p, size)


def df_despike(x: np.ndarray, sr: int = DF_SR, k: float = 5.0, win_ms: float = 8.0, guard_ms: float = 0.5):
    """tools/despike.py: zero samples whose |x| exceeds k x the local median (8 ms), dilated by 0.5 ms."""
    x = np.asarray(x, np.float32)
    if x.size < 8:
        return x
    ax = np.abs(x)
    w = max(3, int(sr * win_ms / 1000) | 1)
    spike = ax > k * (np.median(_reflect_windows(ax, w), axis=1) + 1e-6)
    if not spike.any():
        return x
    g = max(0, int(sr * guard_ms / 1000))
    if g:
        spike = _reflect_windows(spike.astype(np.uint8), 2 * g + 1).max(axis=1).astype(bool)
    y = x.copy()
    y[spike] = 0.0
    return y


def df_keying_ratio(a: np.ndarray, sr: int = DF_SR) -> float:
    """tools/squelch.py keying_ratio: max over 550-800 Hz bins (3-bin smoothed) of p90/p10 of the |STFT| envelope
    (scipy.signal.stft: periodic Hann, boundary=None, zero-padded to whole hops)."""
    a = np.asarray(a, np.float32)
    if a.size < 256:
        return 0.0
    hop = max(1, int(sr * 10.0 / 1000))
    nper = min(max(hop * 2, 512), a.size)
    nadd = (-(a.size - nper) % hop) % nper
    a = np.concatenate([a, np.zeros(nadd, np.float32)])
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nper) / nper)
    idx = np.arange(nper)[None, :] + hop * np.arange((a.size - nper) // hop + 1)[:, None]
    mag = np.abs(np.fft.rfft(a[idx] * win, axis=1)).T          # [freq, frames]
    f = np.fft.rfftfreq(nper, 1.0 / sr)
    band = (f >= 550) & (f <= 800)
    if not band.any() or mag.shape[1] < 4:
        return 0.0
    sub = mag[band]
    if sub.shape[0] >= 3:
        sub = np.stack([sub[max(0, i - 1):i + 2].sum(0) for i in range(sub.shape[0])])
    return float(np.max(np.percentile(sub, 90, axis=1) / (np.percentile(sub, 10, axis=1) + 1e-3)))


def _onepole(x: np.ndarray, alpha: float) -> np.ndarray:
    """scipy.signal.lfilter([alpha], [1, -(1 - alpha)], x)."""
    y = np.empty_like(x)
    acc, b = 0j, 1.0 - alpha
    for i in range(len(x)):
        acc = alpha * x[i] + b * acc
        y[i] = acc
    return y


def df_condition(audio: np.ndarray, sr: int = DF_SR) -> np.ndarray:
    """deepfist/features/conditioner.condition: unit RMS, tone = FFT peak (4096 samples, 400-1200 Hz), complex
    downconvert, two 1-pole low-passes (90 Hz), re-centre at 600 Hz, peak-normalise (unchanged if < 4096 samples)."""
    x = np.asarray(audio, np.float32)
    n = len(x)
    if n < 4096:
        return x
    x = x / (np.sqrt((x * x).mean()) + 1e-9)
    m = min(n, 4096)
    spec = np.abs(np.fft.rfft(x[:m] * np.hanning(m)))
    freqs = np.fft.rfftfreq(m, 1.0 / sr)
    band = np.where((freqs >= 400) & (freqs <= 1200))[0]
    tone = float(freqs[band[spec[band].argmax()]]) if band.size else 600.0
    k = np.arange(n, dtype=np.float64)
    bb = x * np.exp(-2j * np.pi * tone * k / sr)
    alpha = 1.0 - np.exp(-2.0 * np.pi * (90.0 * 0.5) / sr)
    y = _onepole(_onepole(bb, alpha), alpha)
    out = np.real(y * np.exp(2j * np.pi * 600.0 * k / sr)).astype(np.float32)
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def df_spectrogram(x: np.ndarray) -> np.ndarray:
    """deepfist/features/spectrogram.audio_to_spectrogram: torch.stft(256, 48, Hann, center), bins 400-1200 Hz,
    log1p, standardised over the window -> [65, T]."""
    import torch
    t = torch.from_numpy(np.asarray(x, np.float32))
    st = torch.stft(t, n_fft=256, hop_length=48, window=torch.hann_window(256), center=True, return_complex=True)
    s = torch.log1p(st.abs()[32:97])
    s = (s - s.mean()) / (s.std() + 1e-6)
    return s.numpy().astype(np.float32)


def shift_pitch(audio: np.ndarray, fs: int, pitch: float, target: float, out_fs: int) -> np.ndarray:
    """Real audio with `pitch` moved to `target` Hz and resampled to out_fs (an operator tuning the signal)."""
    t = np.arange(len(audio)) / fs
    z = audio * np.exp(-2j * np.pi * pitch * t)
    Z = np.fft.fft(z)
    f = np.fft.fftfreq(len(z), 1.0 / fs)
    Z[np.abs(f) > min(out_fs / 2 - target, target) * 0.98 + 0] = 0     # keep +-(band) around the tone
    zb = np.fft.ifft(Z)
    n = int(round(len(audio) * out_fs / fs))
    tn = np.arange(n) / out_fs
    zr = np.interp(tn, t, zb.real) + 1j * np.interp(tn, t, zb.imag)
    return (2 * np.real(zr * np.exp(2j * np.pi * target * tn))).astype(np.float32)


class DeepFistOnnx:
    """DeepFist's model with its deployment front end. mode "live" = scripts/tci_decode.py defaults: a 6 s rolling
    window decoded every 0.4 s, characters committed once 1.3 s old; the squelch (keying ratio >= 12 in 550-800 Hz,
    the radio's CW pitch ~700 Hz: we tune the clip's pitch to 700 Hz as the operator does) gates each window;
    despike -> conditioner -> spectrogram -> greedy CTC (blank penalty 0); ',' and '.' dropped; '=' printed as a
    line break. The ring starts full of, and the end is flushed with 1.7 s of, noise at the clip's level. mode "offline" = tools/eval_real_session.py:
    non-overlapping 15 s windows (< 1 s dropped), conditioner on (DEEPFIST_CONDITION=1), greedy CTC, joined by ' '."""

    def __init__(self, onnx_path: str | Path = "/mnt/data/subnoise/models/deepfist-exp27/deepfist.onnx",
                 mode: str = "live", threads: int = 2):
        import onnxruntime as ort
        meta = json.loads(Path(str(onnx_path) + ".json").read_text())
        self.tokens = meta["tokens"]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
        self.mode = mode

    def _ids(self, x: np.ndarray):
        lp = self.session.run(None, {"spectrogram": df_spectrogram(x)[None, None]})[0]   # [T, 1, C]
        args = lp.argmax(-1)[:, 0]
        prev, ids, frames = None, [], []
        for t, s in enumerate(args):
            s = int(s)
            if s != prev:
                if s != 0:
                    ids.append(s)
                    frames.append(t)
                prev = s
        return ids, frames, len(args)

    def _text(self, ids) -> str:
        return "".join(self.tokens[i] for i in ids)

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        if self.mode == "offline":
            x = resample_fft(audio, fs, DF_SR)
            parts, win = [], 15 * DF_SR
            for s in range(0, max(1, len(x)), win):
                seg = x[s:s + win]
                if len(seg) < DF_SR:
                    continue
                parts.append(self._text(self._ids(df_condition(seg))[0]))
            return " ".join(parts)
        x = shift_pitch(audio, fs, pitch if pitch else 700.0, 700.0, DF_SR)
        # a receiver always hears band noise: the ring starts full of, and the flush is, noise at the clip's own
        # level (its quietest 20 % of 20 ms frames), not digital silence
        fr = x[:len(x) // 64 * 64].reshape(-1, 64)
        lvl = float(np.sqrt(np.percentile((fr ** 2).mean(1), 20))) if len(fr) else 1e-3
        rng = np.random.default_rng(len(x))
        W, tick, guard = int(6.0 * DF_SR), int(0.4 * DF_SR), 1.3
        x = np.concatenate([x, rng.normal(0, lvl, int(1.7 * DF_SR)).astype(np.float32)])
        ring = rng.normal(0, lvl, W).astype(np.float32)
        committed, idle, out, pos = 0.0, False, [], 0
        while pos < len(x):
            new = x[pos:pos + tick]
            pos += len(new)
            ring = np.concatenate([ring[len(new):], new])
            end = pos / DF_SR
            if df_keying_ratio(ring) < 12.0:                   # squelch: no keyed tone in the window
                if not idle:
                    out.append(" ")
                    idle = True
                committed = max(committed, end - guard)
                continue
            idle = False
            ids, frames, T = self._ids(df_condition(df_despike(ring)))
            start, settle = end - 6.0, end - guard
            emit = [c for c, fr in zip(ids, frames) if committed < start + (fr / max(1, T)) * 6.0 <= settle]
            committed = max(committed, settle)
            if emit:
                out.append(self._text(emit).replace("=", "\n").replace(",", "").replace(".", ""))
        return " ".join("".join(out).split())


# ---- morseformer (sderhy): conformer + RNN-T, ported in subnoise/eval/morseformer_port.py ---------------------------
class MorseformerRnnt:
    """morseformer v0.6.4 `decode` as its CLI runs it: rnnt_phase11b with EMA weights, audio at 8 kHz, front end
    centred on --freq (we pass the clip's detected pitch, as an operator sets it; their default is 600 Hz), streaming
    offline decode (6 s windows, 2 s hop, central commit), greedy RNN-T with the preset's confidence/digit gates
    (live: 0.6 / 0.9; contest: 0.5 / 0.8 with main's 100 Hz band-pass), format_output (BK -> =). No LM (the presets use none); the 'prose' word splitter is not used."""

    def __init__(self, ckpt: str | Path = "/mnt/data/subnoise/models/morseformer/rnnt_phase11b.pt",
                 preset: str = "live", threads: int = 2):
        import torch
        from subnoise.eval import morseformer_port as mp
        torch.set_num_threads(threads)
        self.mp = mp
        self.model = mp.load_rnnt(ckpt)
        self.conf, self.digit, self.bw = mp.PRESETS[preset]

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        x = audio if fs == 8000 else resample_fft(audio, fs, 8000)
        tone = float(pitch) if pitch and 150 < pitch < 3800 else 600.0
        return self.mp.decode_offline(self.model, np.asarray(x, np.float32), 8000, tone, conf=self.conf,
                                      digit=self.digit, bandwidth=self.bw)


# ---- CW-Former v1 (parsimo2010/CWNet, CWformer's predecessor) --------------------------------------------------------
# Pinned: github.com/parsimo2010/CWNet afdee4eb74 (2026-04-16, MIT), deploy/{cwformer_int8,cwformer_fp32}.onnx,
# deploy/mel_config.json, deploy/inference_onnx.py (MelComputer, greedy_ctc_decode, CWFormerONNX.decode_audio,
# merge_all_windows). Synthetic training only, months before cw-morse1: an uncontaminated CWformer ancestor.
CWNET_TOKENS = (["<blank>", " "] + [chr(c) for c in range(65, 91)] + [str(d) for d in range(10)] + list(".,?/(&=+")
                + ["AR", "SK", "BT", "KN", "AS", "CT"])


def cwnet_mel_filterbank(n_fft: int, sr: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)                               # noqa: E731
    hz = 700.0 * (10.0 ** (np.linspace(mel(f_min), mel(f_max), n_mels + 2) / 2595.0) - 1.0)
    ff = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, len(ff)), np.float32)
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((ff - lo) / max(c - lo, 1e-10), (hi - ff) / max(hi - c, 1e-10)), 0.0, None)
    return fb


def cwnet_merge_two(a: str, b: str) -> str:
    """inference_onnx.merge_two_texts: word overlap (>= 60 % matching, longer overlap preferred, longer word kept),
    else the longest common substring (>= 3 characters), else joined with a space."""
    from difflib import SequenceMatcher
    if not a:
        return b
    if not b:
        return a
    wa, wb = a.split(), b.split()
    best_i, best = 0, 0.0
    for i in range(1, min(len(wa), len(wb)) + 1):
        m = sum(x == y for x, y in zip(wa[-i:], wb[:i]))
        if m < 1:
            continue
        r = m / i
        s = r + i / 10000.0
        if s > best and r >= 0.6:
            best, best_i = s, i
    if best_i >= 1:
        ov = [y if x == y else (x if len(x) > len(y) else y) for x, y in zip(wa[-best_i:], wb[:best_i])]
        return " ".join(wa[:-best_i] + ov + wb[best_i:])
    k = min(len(a), len(b))
    tail, head = a[-k:], b[:k]
    mt = SequenceMatcher(None, tail, head, autojunk=False).find_longest_match(0, len(tail), 0, len(head))
    if mt.size >= 3:
        return a[:len(a) - len(tail) + mt.a] + b[mt.b:]
    return a + " " + b


class CWNetV1:
    """CW-Former v1 as deploy/inference_onnx.py decodes a file (CLI defaults): audio at 16 kHz, 8 s windows every
    4 s (the last one if >= 2 s), log-mel (periodic Hann 400, hop 160, 40 mels 200-1400 Hz, centre zero pad) of
    the window's real samples, greedy CTC per window, texts merged by word overlap. Clips <= 8 s: one window."""

    def __init__(self, root: str | Path = "/mnt/data/subnoise/models/cwnet-v1/deploy", precision: str = "int8",
                 threads: int = 2):
        import onnxruntime as ort
        root = Path(root)
        cfg = json.loads((root / "mel_config.json").read_text())
        self.sr, self.n_fft, self.hop = cfg["sample_rate"], cfg["n_fft"], cfg["hop_length"]
        self.win = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(self.n_fft) / self.n_fft))).astype(np.float32)
        self.fb = cwnet_mel_filterbank(self.n_fft, self.sr, cfg["n_mels"], cfg["f_min"], cfg["f_max"])
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(root / f"cwformer_{precision}.onnx"), opt,
                                            providers=["CPUExecutionProvider"])

    def mel(self, x: np.ndarray) -> np.ndarray:
        p = np.pad(x, (self.n_fft // 2, self.n_fft // 2)).astype(np.float32)
        n = (len(p) - self.n_fft) // self.hop + 1
        fr = np.lib.stride_tricks.sliding_window_view(p, self.n_fft)[::self.hop][:n]
        pw = np.abs(np.fft.rfft(fr * self.win, n=self.n_fft)) ** 2
        return np.log(pw @ self.fb.T + 1e-6).astype(np.float32)

    def _window(self, x: np.ndarray) -> str:
        m = self.mel(x)
        lp, tl = self.session.run(None, {"mel": m[None], "mel_lengths": np.array([len(m)], np.int64)})
        idx = lp[:int(tl[0]), 0, :].argmax(-1)
        out, prev = [], -1
        for i in idx:
            if i != prev and i != 0:
                out.append(CWNET_TOKENS[int(i)])
            prev = i
        return "".join(out).strip()

    def decode(self, audio: np.ndarray, fs: int, pitch: float | None = None) -> str:
        x = resample_fft(np.asarray(audio, np.float32), fs, self.sr) if fs != self.sr else audio
        W, S = 8 * self.sr, 4 * self.sr
        if len(x) <= W:
            return self._window(x)
        texts, pos = [], 0
        while pos < len(x):
            chunk = x[pos:pos + W]
            if len(chunk) < W // 4:
                break
            texts.append(self._window(chunk))
            pos += S
        res = texts[0]
        for t in texts[1:]:
            if t:
                res = cwnet_merge_two(res, t)
        return res.strip()
