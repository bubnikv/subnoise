"""morseformer (github.com/sderhy/morseformer, v0.6.4 = 76682f0ce4734cc73ff3db3a0fcbc55c40f353f6, Apache-2.0,
Copyright sderhy) inference path, ported for subnoise's external-decoder comparison.

Ported, not imported: morseformer/features/frontend.py (Butterworth band-pass + Hilbert envelope + log + box
decimation to 500 frames/s + per-window standardisation; scipy's butter/sosfiltfilt/hilbert reimplemented in numpy),
morseformer/models/{conformer,acoustic,rnnt}.py (module and parameter names kept so the checkpoint's state dict
loads unchanged), RnntModel.greedy_rnnt_decode_aligned (confidence and digit gates) and
morseformer/decoding/streaming.py (6 s windows every 2 s, each committing its central 2 s), core/tokenizer.py and
decoding/postprocess.format_output. The checkpoint is read with torch.load(weights_only=True); the EMA weights
overlay the model weights as scripts/decode_audio.py does.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

VOCAB = ["<blank>", " "] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("0123456789") + list(".,?!/=+-") + ["É", "À", "'"]
BLANK = 0
# (confidence, digit threshold, front-end bandwidth Hz); "contest" = main after v0.6.4 (ec74716: 100 Hz band-pass),
# "contest064" = the v0.6.4 contest preset
PRESETS = {"live": (0.6, 0.90, 200.0), "prose": (0.6, 0.90, 200.0), "contest": (0.5, 0.80, 100.0),
           "contest064": (0.5, 0.80, 200.0), "conservative": (0.75, 0.95, 200.0), "raw": (0.0, None, 200.0)}


# ---- front end ---------------------------------------------------------------------------------------------------
def butter_band_sos(order: int, low: float, high: float, fs: float):
    """scipy.signal.butter(order, [low, high], 'band', fs=fs, output='sos') up to section pairing (which does not
    change the cascade): analog prototype -> lp2bp -> bilinear, conjugate pole pairs with zeros at +1/-1."""
    m = np.arange(-order + 1, order, 2)
    p = -np.exp(1j * np.pi * m / (2 * order))
    w = 4.0 * np.tan(np.pi * np.array([low, high]) / fs)            # pre-warped, fs normalised to 2
    bw, wo = w[1] - w[0], np.sqrt(w[0] * w[1])
    pl = p * bw / 2
    pb = np.concatenate([pl + np.sqrt(pl ** 2 - wo ** 2), pl - np.sqrt(pl ** 2 - wo ** 2)])
    k = bw ** order
    zb = np.zeros(order)
    pz = (4 + pb) / (4 - pb)
    k = k * np.real(np.prod(4 - zb) / np.prod(4 - pb))
    up = pz[pz.imag > 1e-12]
    assert len(up) == order, "band-pass poles must form conjugate pairs"
    sos = []
    for i, q in enumerate(sorted(up, key=lambda q: abs(q))):
        g = k if i == 0 else 1.0
        sos.append([g, 0.0, -g, 1.0, -2 * q.real, abs(q) ** 2])
    return np.array(sos)


def _sos_state_space(sos):
    """Series connection of transposed direct-form-II sections -> (A, B, C, D)."""
    A = np.zeros((0, 0)); B = np.zeros(0); C = np.zeros(0); D = 1.0
    for b0, b1, b2, _, a1, a2 in sos:
        A2 = np.array([[-a1, 1.0], [-a2, 0.0]]); B2 = np.array([b1 - a1 * b0, b2 - a2 * b0])
        C2 = np.array([1.0, 0.0]); D2 = b0
        n = len(B)
        An = np.zeros((n + 2, n + 2)); An[:n, :n] = A; An[n:, :n] = np.outer(B2, C); An[n:, n:] = A2
        A, B, C, D = An, np.concatenate([B, B2 * D]), np.concatenate([D2 * C, C2]), D2 * D
    return A, B, C, D


@lru_cache(maxsize=64)
def _filter_kernels(low: float, high: float, fs: float, L: int = 4096):
    """Impulse response h, zero-input responses M (y[n] = M[n] @ s0) and the steady state for a unit constant input
    of the cascade: an exact linear filter as convolution + transient (truncated where the response is < 1e-12)."""
    A, B, C, D = _sos_state_space(butter_band_sos(4, low, high, fs))
    M = np.empty((L, len(B)))
    row = C.copy()
    for n in range(L):
        M[n] = row
        row = row @ A
    h = np.concatenate([[D], M[:-1] @ B])
    ss = np.linalg.solve(np.eye(len(B)) - A, B)                    # scipy.signal.sosfilt_zi (cascade steady state)
    return h, M, ss


def _filt(x, h, M, s0):
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(n + len(h))))
    y = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(h, nf), nf)[:n]
    m = min(n, len(M))
    y[:m] += M[:m] @ s0
    return y


def sosfiltfilt_band(x: np.ndarray, low: float, high: float, fs: float) -> np.ndarray:
    """scipy.signal.sosfiltfilt(butter(4, [low, high], 'band'), x): odd extension by 27 samples (3 x (2 x 4 + 1)),
    steady-state initial conditions scaled by the first sample of each pass."""
    h, M, ss = _filter_kernels(round(low, 6), round(high, 6), float(fs))
    pad = 27
    x = np.asarray(x, np.float64)
    if len(x) <= pad:
        raise ValueError("input too short for sosfiltfilt padding")
    ext = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    y = _filt(ext, h, M, ss * ext[0])
    y = _filt(y[::-1], h, M, ss * y[-1])[::-1]
    return y[pad:-pad]


def hilbert_env(x: np.ndarray) -> np.ndarray:
    n = len(x)
    X = np.fft.fft(x)
    w = np.zeros(n)
    if n % 2 == 0:
        w[0] = w[n // 2] = 1; w[1:n // 2] = 2
    else:
        w[0] = 1; w[1:(n + 1) // 2] = 2
    return np.abs(np.fft.ifft(X * w))


def extract_features(audio: np.ndarray, fs: int = 8000, tone: float = 600.0, bandwidth: float = 200.0,
                     frame_rate: int = 500) -> np.ndarray:
    hop = fs // frame_rate
    if audio.size < hop * 2:
        return np.zeros((0, 1), np.float32)
    lo = max(1.0, tone - bandwidth / 2); hi = min(fs / 2 - 1.0, tone + bandwidth / 2)
    x = sosfiltfilt_band(np.asarray(audio, np.float32), lo, hi, fs).astype(np.float32)
    env = hilbert_env(x).astype(np.float32)
    le = np.log(env + 1e-6).astype(np.float32)
    nfr = le.size // hop
    fr = le[:nfr * hop].reshape(nfr, hop).mean(1).astype(np.float32)
    mu, sd = float(fr.mean()), float(fr.std())
    fr = (fr - mu) if sd < 1e-8 else (fr - mu) / sd
    return fr.astype(np.float32)[:, None]


# ---- model (names as in morseformer.models) ----------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)),
                             persistent=False)

    def forward(self, t, device, dtype):
        f = torch.outer(torch.arange(t, device=device, dtype=torch.float32), self.inv_freq.to(device))
        return f.cos().to(dtype), f.sin().to(dtype)


def _rope(x, cos, sin):
    c = torch.cat((cos, cos), -1); s = torch.cat((sin, sin), -1)
    x1, x2 = x.chunk(2, dim=-1)
    return x * c + torch.cat((-x2, x1), -1) * s


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.d, self.h, self.hd = d, h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = RotaryEmbedding(self.hd)

    def forward(self, x, key_padding_mask=None):
        b, t, _ = x.shape
        q, k, v = (z.transpose(1, 2) for z in self.qkv(x).reshape(b, t, 3, self.h, self.hd).unbind(2))
        cos, sin = self.rope(t, x.device, x.dtype)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        m = None if key_padding_mask is None else (~key_padding_mask)[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return self.out(o.transpose(1, 2).reshape(b, t, self.d))


class FeedForwardModule(nn.Module):
    def __init__(self, d, e):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, d * e, bias=False)
        self.ff2 = nn.Linear(d * e, d, bias=False)

    def forward(self, x):
        return x + 0.5 * self.ff2(F.silu(self.ff1(self.norm(x))))


class ConvolutionModule(nn.Module):
    def __init__(self, d, k=31):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw_conv_1 = nn.Conv1d(d, 2 * d, 1)
        self.dw_conv = nn.Conv1d(d, d, k, groups=d, padding=k // 2)
        self.post_norm = nn.LayerNorm(d)
        self.pw_conv_2 = nn.Conv1d(d, d, 1)

    def forward(self, x, padding_mask=None):
        y = F.glu(self.pw_conv_1(self.norm(x).transpose(1, 2)), dim=1)
        if padding_mask is not None:
            y = y.masked_fill(padding_mask[:, None, :], 0.0)
        y = F.silu(self.post_norm(self.dw_conv(y).transpose(1, 2)))
        return x + self.pw_conv_2(y.transpose(1, 2)).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d, h, e=4, k=31):
        super().__init__()
        self.ff1 = FeedForwardModule(d, e)
        self.mhsa_norm = nn.LayerNorm(d)
        self.mhsa = MultiHeadSelfAttention(d, h)
        self.conv = ConvolutionModule(d, k)
        self.ff2 = FeedForwardModule(d, e)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x, padding_mask=None):
        x = self.ff1(x)
        x = x + self.mhsa(self.mhsa_norm(x), key_padding_mask=padding_mask)
        x = self.conv(x, padding_mask=padding_mask)
        return self.final_norm(self.ff2(x))


class ConvSubsampling(nn.Module):
    def __init__(self, cin, d):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(cin, d // 2, 3, 2, 1), nn.SiLU(), nn.Conv1d(d // 2, d, 3, 2, 1), nn.SiLU())

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class AcousticModel(nn.Module):
    def __init__(self, d=144, h=4, layers=8, e=4, k=31, vocab=49):
        super().__init__()
        self.subsample = ConvSubsampling(1, d)
        self.blocks = nn.ModuleList([ConformerBlock(d, h, e, k) for _ in range(layers)])
        self.head = nn.Linear(d, vocab)

    def encode(self, x, lengths):
        x = self.subsample(x)
        lo = (lengths + 1) // 2
        lo = (lo + 1) // 2
        mask = torch.arange(x.size(1), device=x.device)[None] >= lo[:, None]
        for b in self.blocks:
            x = b(x, padding_mask=mask)
        return x, lo


class PredictionNetwork(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.lstm = nn.LSTM(d, d, num_layers=1, batch_first=True)

    def step(self, tok, state=None):
        return self.lstm(self.embed(tok), state)


class JointNetwork(nn.Module):
    def __init__(self, de, dp, dj, vocab):
        super().__init__()
        self.enc_proj = nn.Linear(de, dj, bias=False)
        self.pred_proj = nn.Linear(dp, dj, bias=False)
        self.out = nn.Linear(dj, vocab)

    def forward(self, f, g):
        return self.out(torch.tanh(self.enc_proj(f).unsqueeze(2) + self.pred_proj(g).unsqueeze(1)))


class RnntModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        e = cfg["encoder"]
        self.acoustic = AcousticModel(e["d_model"], e["n_heads"], e["n_layers"], e["ff_expansion"], e["conv_kernel"],
                                      e["vocab_size"])
        self.pred = PredictionNetwork(cfg["vocab_size"], cfg["d_pred"])
        self.joint = JointNetwork(e["d_model"], cfg["d_pred"], cfg["d_joint"], cfg["vocab_size"])

    @torch.no_grad()
    def greedy_aligned(self, feats, max_emit=5, conf=0.0, digit=None):
        """RnntModel.greedy_rnnt_decode_aligned for one item: [(token, encoder frame)]."""
        x = torch.from_numpy(feats)[None]
        enc, lo = self.acoustic.encode(x, torch.tensor([feats.shape[0]]))
        digits = set(range(28, 38)) if digit is not None else set()
        hyp = []
        g, state = self.pred.step(torch.tensor([[BLANK]]))
        for t in range(int(lo[0])):
            f = enc[:, t:t + 1]
            for _ in range(max_emit):
                logits = self.joint(f, g)[0, 0, 0]
                if conf > 0.0 or digit is not None:
                    pr = torch.softmax(logits, -1)
                    tok = int(pr.argmax())
                    if tok != BLANK:
                        thr = digit if tok in digits else conf
                        if thr > 0.0 and float(pr[tok]) < thr:
                            break
                else:
                    tok = int(logits.argmax())
                if tok == BLANK:
                    break
                hyp.append((tok, t))
                g, state = self.pred.step(torch.tensor([[tok]]), state)
        return hyp


def load_rnnt(path, use_ema=True) -> RnntModel:
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    state = dict(ck["model"])
    if use_ema and ck.get("ema"):
        state.update({k: v for k, v in ck["ema"].items() if k in state})
    m = RnntModel(ck["config"]["model"])
    m.load_state_dict(state)
    return m.eval()


# ---- streaming decode (decoding/streaming.py decode_offline) -------------------------------------------------------
def decode_offline(model: RnntModel, audio: np.ndarray, fs: int = 8000, tone: float = 600.0, window_s=6.0, hop_s=2.0,
                   conf=0.6, digit=0.9, bandwidth=200.0, frame_rate=500) -> str:
    win, hop = int(round(window_s * fs)), int(round(hop_s * fs))
    spf = fs * 4 // frame_rate                                   # samples per encoder frame
    total = len(audio)
    committed = 0
    out = []

    def run(start, seg, first, final):
        nonlocal committed
        if seg.size == 0:
            return
        feats = extract_features(seg, fs, tone, bandwidth, frame_rate)
        if feats.shape[0] == 0:
            return
        aligned = model.greedy_aligned(feats, 5, conf, digit)
        centre = start + win // 2
        lo, hi = centre - hop // 2, centre + (hop - hop // 2)
        if first:
            lo = 0
        if final:
            hi = start + seg.size
            if not first:
                lo = committed
        lo = max(lo, committed)
        hi = max(hi, lo)
        keep = [tok for tok, fr in aligned if lo <= start + fr * spf < hi and start + fr * spf >= committed]
        committed = hi
        out.append("".join(VOCAB[t] for t in keep if t != BLANK))

    i = 0
    while total >= i * hop + win:                                # every full window
        run(i * hop, audio[i * hop:i * hop + win], i == 0, False)
        i += 1
    origin = i * hop if i else 0                                 # flush: the buffer left after the last drop
    if committed < total and total > origin:
        run(origin, audio[origin:], i == 0, True)
    return format_output("".join(out).strip())


def format_output(text: str) -> str:
    import re
    text = re.sub(r"\bBK\b", "=", text)
    return re.sub(r"(=|\bKN\b)[ \t]*", lambda m: m.group(1) + "\n", text).rstrip("\n")
