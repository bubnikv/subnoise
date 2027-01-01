"""Narrow conformer CTC decoder, layer-for-layer equivalent of deepcw-engine `model_narrow.onnx`.

Graph recovered from the ONNX export (opset 18, pytorch 2.10):
  input [B, C, T, F=3] (log1p noise-normalised |STFT|, 3 bins around 800 Hz, 15 ms hop)
  frontend: Conv2d(C,12,3,s=(2,2),p=1,no bias) GroupNorm(6) ReLU
            Conv2d(12,24,3,s=(1,2),p=1,no bias) GroupNorm(8) ReLU     -> [B,24,T/2,1]
  Linear(24*F', 64) LayerNorm + sinusoidal absolute PE
  3 x Conformer block (d=64, 4 heads, FFN 128 SiLU macaron x0.5, GLU conv module k=15
                       without BatchNorm, final LayerNorm)
  LayerNorm, Linear(64, 42), log_softmax           -> [B, T/2, 42]
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig



# The element head's classes (CWformer's element CTC): CTC blank, dit, dah, letter gap, word gap.
N_ELEM = 5


def element_targets(chars: list[int]) -> list[int]:
    """Our CTC label (indices into CHARS) -> the element sequence: each character's dits (1) and dahs (2), a letter
    gap (3) between the characters of a word, a word gap (4) at a space."""
    from .config import CHARS
    from .sim.morse import MORSE
    out: list[int] = []
    for i in chars:
        ch = CHARS[i]
        if ch == " ":
            if out and out[-1] == 3:
                out[-1] = 4
            elif out and out[-1] != 4:
                out.append(4)
            continue
        code = MORSE.get(ch)
        if not code:
            continue
        out.extend(1 if e == "." else 2 for e in code)
        out.append(3)
    while out and out[-1] in (3, 4):
        out.pop()
    return out


def _in_proj(mha, y):
    """The attention's QKV projection; int8 emulation (subnoise/quant.py) quantises its input per frame."""
    bits = getattr(mha, "fake_quant_bits", 0)
    if bits:
        from .quant import fake_quant_rows
        y = fake_quant_rows(y, -1, bits)
    return F.linear(y, mha.in_proj_weight, mha.in_proj_bias)

class AutocastLayerNorm(nn.LayerNorm):
    """LayerNorm that computes in bf16 under CUDA autocast (autocast would run it in fp32 with a cast on each
    side: ~19 % of a training step). Outside autocast (evaluation, export) it is plain fp32 nn.LayerNorm, and
    its state dict is the same."""

    def forward(self, x):
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                return F.layer_norm(x.to(torch.bfloat16), self.normalized_shape, self.weight.to(torch.bfloat16),
                                    self.bias.to(torch.bfloat16), self.eps)
        return super().forward(x)


def use_bf16_layernorm(model: nn.Module) -> nn.Module:
    """Swap every nn.LayerNorm for AutocastLayerNorm, in place (same parameters)."""
    for mod in list(model.modules()):
        for name, ch in list(mod.named_children()):
            if type(ch) is nn.LayerNorm:
                new = AutocastLayerNorm(ch.normalized_shape, eps=ch.eps, elementwise_affine=ch.elementwise_affine)
                new.load_state_dict(ch.state_dict())
                setattr(mod, name, new.to(ch.weight.device))
    return model


class FeedForward(nn.Module):
    def __init__(self, d: int, ff: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.linear1 = nn.Linear(d, ff)
        self.linear2 = nn.Linear(ff, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.dropout(F.silu(self.linear1(self.norm(x))))
        return self.dropout(self.linear2(y))


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pointwise_in = nn.Conv1d(d, 2 * d, 1)
        self.depthwise = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.pointwise_out = nn.Conv1d(d, d, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        y = self.norm(x).transpose(1, 2)  # [B, d, T]
        y = F.glu(self.pointwise_in(y), dim=1)
        if pad_mask is not None:
            y = y.masked_fill(pad_mask[:, None, :], 0.0)
        y = F.silu(self.depthwise(y))
        y = self.pointwise_out(y)
        return self.dropout(y.transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.rel_max = cfg.rel_max
        if cfg.pos_enc == "rel":
            self.rel_bias = nn.Parameter(torch.zeros(cfg.n_heads, 2 * cfg.rel_max + 1))
        self.ffn1 = FeedForward(d, cfg.ff_dim, cfg.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.conv_module = ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.ffn2 = FeedForward(d, cfg.ff_dim, cfg.dropout)
        self.final_norm = nn.LayerNorm(d)

    def attention(self, y, bias, pad_mask):
        """nn.MultiheadAttention's projections with an additive [h, T, T] bias (band mask, relative bias)."""
        mha = self.self_attn
        b, t, d = y.shape
        h = self.n_heads
        q, k, v = _in_proj(mha, y).view(b, t, 3, h, d // h).permute(2, 0, 3, 1, 4)
        mask = bias[None].to(q.dtype)
        if pad_mask is not None:
            mask = mask.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        tp = (t + 7) // 8 * 8 if q.is_cuda else t   # CUDA's efficient kernel wants 8-aligned mask rows
        if tp != t:                                 # pad the sequence: padded keys -inf, padded queries dropped
            q, k, v = (F.pad(z, (0, 0, 0, tp - t)) for z in (q, k, v))
            mask = F.pad(F.pad(mask, (0, tp - t), value=float("-inf")), (0, 0, 0, tp - t), value=0.0)
        if getattr(mha, "fake_quant_attn", 0):     # int8 attention products (subnoise/quant.attn_int8)
            from .quant import attn_int8
            o = attn_int8(q, k, v, mask, mha.fake_quant_attn)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               dropout_p=mha.dropout if self.training else 0.0)
        return mha.out_proj(o[:, :, :t].transpose(1, 2).reshape(b, t, d))

    def flex_attention(self, y, pad_mask, band):
        """The same attention through FlexAttention (training's compiled path, NarrowConformer.use_flex): the band
        as a block mask (blocks outside it skipped), the relative bias added inside the kernel (no [h, T, T]
        tensor). band: (left, right) in this block's frames or None (full attention)."""
        from torch.nn.attention.flex_attention import flex_attention
        mha = self.self_attn
        b, t, d = y.shape
        h = self.n_heads
        if self.training and mha.dropout > 0:
            raise ValueError("FlexAttention has no attention dropout: train with --dropout 0")
        q, k, v = _in_proj(mha, y).view(b, t, 3, h, d // h).permute(2, 0, 3, 1, 4)
        rel = self.rel_bias if hasattr(self, "rel_bias") else None
        R = self.rel_max

        def score_mod(score, bi, hi, qi, ki):
            if rel is None:
                return score
            return score + rel[hi, (ki - qi).clamp(-R, R) + R].to(score.dtype)
        lens = (~pad_mask).sum(1) if pad_mask is not None else None
        bm = _flex_block_mask(t, band, lens, q.device)
        o = flex_attention(q, k, v, score_mod=score_mod, block_mask=bm)
        return mha.out_proj(o.transpose(1, 2).reshape(b, t, d))

    def forward(self, x, pad_mask=None, band=None):
        """band: None (the reference's full attention), an additive [T, T] mask (0 / -inf) for this block, or
        ("flex", left, right) / ("flex",) for the FlexAttention path."""
        x = x + 0.5 * self.ffn1(x)
        if isinstance(band, tuple):
            y = self.flex_attention(self.attn_norm(x), pad_mask, band[1:] if len(band) == 3 else None)
        elif band is None and not hasattr(self, "rel_bias") and not (getattr(self.self_attn, "fake_quant_bits", 0)
                                                              or getattr(self.self_attn, "fake_quant_attn", 0)):
            y = self.attn_norm(x).transpose(0, 1)  # MHA is seq-first in the reference
            y, _ = self.self_attn(y, y, y, key_padding_mask=pad_mask, need_weights=False)
            y = y.transpose(0, 1)
        else:
            t = x.shape[1]
            bias = torch.zeros(self.n_heads, t, t, device=x.device) + (band if band is not None else 0.0)
            if hasattr(self, "rel_bias"):
                pos = torch.arange(t, device=x.device)
                off = (pos[None, :] - pos[:, None]).clamp(-self.rel_max, self.rel_max) + self.rel_max
                bias = bias + self.rel_bias[:, off]
            y = self.attention(self.attn_norm(x), bias, pad_mask)
        x = x + self.attn_dropout(y)
        x = x + self.conv_module(x, pad_mask)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


_FLEX_MASKS: dict = {}


def _flex_block_mask(t: int, band, lens, device):
    """FlexAttention block mask: the band (q - left <= k <= q + right) and valid keys (k < lens[b]); cached by
    shape when there is no padding (training's fixed windows)."""
    from torch.nn.attention.flex_attention import create_block_mask
    key = (t, band, str(device))
    if lens is None and key in _FLEX_MASKS:
        return _FLEX_MASKS[key]
    left, right = band if band is not None else (None, None)

    def mask_mod(bi, hi, qi, ki):
        ok = ki >= 0
        if band is not None:
            ok = ok & (ki - qi >= -left) & (ki - qi <= right)
        if lens is not None:
            ok = ok & (ki < lens[bi])
        return ok
    bm = create_block_mask(mask_mod, B=None if lens is None else lens.shape[0], H=None, Q_LEN=t, KV_LEN=t,
                           device=device)
    if lens is None:
        _FLEX_MASKS[key] = bm
    return bm


class RateBlock(nn.Module):
    """A conformer block at `rate` x the output frame period: pairs (rate 2) merged by a learned projection of their
    concatenation, the block run on the merged frames, its change repeated back to the output rate and added (the
    full-rate stream passes through untouched where the block adds nothing)."""

    def __init__(self, cfg: ModelConfig, rate: int):
        super().__init__()
        self.rate = rate
        self.block = ConformerBlock(cfg)
        d = cfg.d_model
        self.down = nn.Linear(rate * d, d)
        with torch.no_grad():                   # start as the average of the merged frames
            self.down.weight.copy_(torch.cat([torch.eye(d) / rate] * rate, 1))
            self.down.bias.zero_()

    def forward(self, x, pad_mask=None, band=None):
        b, t, d = x.shape
        r = self.rate
        tp = (t + r - 1) // r * r
        xp = F.pad(x, (0, 0, 0, tp - t))
        if pad_mask is not None:
            xp = xp.masked_fill(F.pad(pad_mask, (0, tp - t), value=True)[..., None], 0.0)
        z = self.down(xp.reshape(b, tp // r, r * d))
        m = pad_mask[:, ::r] if pad_mask is not None else None
        y = self.block(z, m, band)
        return x + (y - z).repeat_interleave(r, dim=1)[:, :t]


def layer_rates(cfg: ModelConfig) -> list[int]:
    if not cfg.layer_rates:
        return [1] * cfg.n_layers
    r = [int(v) for v in cfg.layer_rates.split(",")]
    if len(r) != cfg.n_layers or any(v not in (1, 2) for v in r):
        raise ValueError(f"layer_rates {cfg.layer_rates!r}: one rate (1 or 2) per layer ({cfg.n_layers})")
    return r


class TCNBlock(nn.Module):
    """x + PW(SiLU(DW(LN(x)))): a depthwise conv of `kernel` taps at `dilation` along time (causal but for
    `right` frames of look-ahead), then a pointwise linear; per-frame LayerNorm, so it streams."""

    def __init__(self, d: int, kernel: int, dilation: int, right: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.left, self.right = (kernel - 1) * dilation - right, right
        self.dw = nn.Conv1d(d, d, kernel, dilation=dilation, groups=d)
        self.pw = nn.Linear(d, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None, band=None):
        y = self.norm(x)
        if pad_mask is not None:
            y = y.masked_fill(pad_mask[..., None], 0.0)
        y = F.pad(y.transpose(1, 2), (self.left, self.right))
        y = F.silu(self.dw(y)).transpose(1, 2)
        return x + self.dropout(self.pw(y))


class GRUEncoder(nn.Module):
    """Unidirectional GRU layers with a residual and a final LayerNorm."""

    def __init__(self, d: int, layers: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None, band=None):
        return self.norm(x + self.gru(x)[0])


def tcn_rights(cfg: ModelConfig) -> list[int]:
    """Look-ahead frames per TCN block: the total given to the first blocks, each at most its own span."""
    left = cfg.tcn_lookahead
    out = []
    for i in range(cfg.tcn_blocks):
        span = (cfg.tcn_kernel - 1) * 2 ** i
        r = min(left, span)
        out.append(r)
        left -= r
    return out


class Frontend(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c1, c2 = cfg.frontend_channels
        g1, g2 = cfg.frontend_groups
        self.conv1 = nn.Conv2d(cfg.in_channels, c1, 3, stride=(2, 2), padding=1, bias=False)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=(1, 2), padding=1, bias=False)
        if cfg.frontend_norm == "batch":   # per-frame at inference (running statistics): no window statistic
            self.norm1, self.norm2 = nn.BatchNorm2d(c1), nn.BatchNorm2d(c2)
        else:
            self.norm1, self.norm2 = nn.GroupNorm(g1, c1), nn.GroupNorm(g2, c2)
        f = cfg.n_freq_bins
        f = (f - 1) // 2 + 1
        f = (f - 1) // 2 + 1
        self.out_dim = c2 * f
        # Optional uint8 fake-quant of conv inputs (reference export uses QDQ with these scales).
        self.act_scales: tuple[float, float] | None = None

    @staticmethod
    def _fq(x, scale):
        return torch.fake_quantize_per_tensor_affine(x, scale, 0, 0, 255)

    def forward(self, x):  # [B, C, T, F]
        if self.act_scales:
            x = self._fq(x, self.act_scales[0])
        x = F.relu(self.norm1(self.conv1(x)))
        if self.act_scales:
            x = self._fq(x, self.act_scales[1])
        x = F.relu(self.norm2(self.conv2(x)))
        b, c, t, f = x.shape
        return x.permute(0, 2, 1, 3).reshape(b, t, c * f)


class CoherentBank(nn.Module):
    """Learned coherent integrators (track B, C2): k complex FIR filters of `taps` frames along time on each bin's
    complex sequence (Re, Im channels, frame-start phase reference), then log1p|.|. Invariant to the absolute
    phase by construction; a filter's length is its coherent span, its phase ramp the frequency it integrates
    at. Initialised as a bank of Hann windows of several lengths at several residual offsets (+-6.25 Hz)."""

    def __init__(self, k: int, taps: int, fps: float = 3200 / 48):
        super().__init__()
        self.k, self.taps = k, taps
        lengths = np.linspace(5, taps, 4).round().astype(int) | 1
        offsets = np.array([-4.5, -1.5, 1.5, 4.5])
        w = np.zeros((k, 2, taps), np.float32)
        for i in range(k):
            L, f = lengths[i % 4], offsets[(i // 4) % 4]
            h = np.zeros(taps)
            a = (taps - L) // 2
            h[a:a + L] = np.hanning(L + 2)[1:-1]
            ph = -2 * np.pi * f * (np.arange(taps) - taps // 2) / fps
            c = h * np.exp(1j * ph)
            c /= np.sqrt((np.abs(c) ** 2).sum())
            w[i, 0], w[i, 1] = c.real, c.imag
        self.weight = nn.Parameter(torch.from_numpy(w))

    def forward(self, re, im):          # [B, T, F] each -> [B, k, T, F]
        b, t, f = re.shape
        x = torch.stack([re, im], 1).permute(0, 3, 1, 2).reshape(b * f, 2, t)
        wr, wi = self.weight[:, 0], self.weight[:, 1]
        W = torch.cat([torch.stack([wr, -wi], 1), torch.stack([wi, wr], 1)], 0)      # complex as real
        y = F.conv1d(x, W, padding=self.taps // 2)
        mag = torch.sqrt(y[:, :self.k] ** 2 + y[:, self.k:] ** 2 + 1e-8)
        return torch.log1p(mag).reshape(b, f, self.k, t).permute(0, 2, 3, 1)


def sinusoidal_pe(length: int, d: int, device, dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(length, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class NarrowConformer(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        if cfg.coh_bank > 0:
            if cfg.input_repr != "linear":
                raise ValueError("coh_bank needs input_repr 'linear'")
            self.coh = CoherentBank(cfg.coh_bank, cfg.coh_taps)
            per = cfg.in_channels // self.n_ant()                   # [L (, gain), Re, Im] per antenna
            cfg = dataclasses.replace(cfg, in_channels=self.n_ant() * (per - 2 + cfg.coh_bank))
        self.frontend = Frontend(cfg)
        self.input_projection = nn.Linear(self.frontend.out_dim, cfg.d_model)
        self.input_norm = nn.LayerNorm(cfg.d_model)
        self.input_dropout = nn.Dropout(cfg.dropout)
        if cfg.encoder == "tcn":
            self.encoder = nn.ModuleList([TCNBlock(cfg.d_model, cfg.tcn_kernel, 2 ** i, r, cfg.dropout)
                                          for i, r in enumerate(tcn_rights(cfg))])
        elif cfg.encoder == "gru":
            self.encoder = nn.ModuleList([GRUEncoder(cfg.d_model, cfg.n_layers, cfg.dropout)])
        else:
            self.encoder = nn.ModuleList([ConformerBlock(cfg) if r == 1 else RateBlock(cfg, r)
                                          for r in layer_rates(cfg)])
        self.output_norm = nn.LayerNorm(cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.num_classes)
        if cfg.aux_heads:
            self.aux_key = nn.Linear(cfg.d_model, 1)
            self.aux_snr = nn.Linear(cfg.d_model, 1)
        if cfg.elem_head:
            self.aux_elem = nn.Linear(cfg.d_model, N_ELEM)
        if getattr(cfg, "trunc_head", False):
            self.aux_trunc = nn.Linear(cfg.d_model, 2)
        if getattr(cfg, "join_head", False):
            self.aux_join = nn.Linear(cfg.d_model, 1)
        if cfg.edge_taper > 0:
            self.edge = nn.Parameter(torch.zeros(2, cfg.d_model))   # [start, end]
        if getattr(cfg, "fake_quant_act", 0) > 0:     # int8 emulation (evaluation only; subnoise/quant.py)
            from .quant import apply_act_quant
            apply_act_quant(self, cfg.fake_quant_act)
        if getattr(cfg, "fake_quant_attn", 0) > 0:    # int8 attention products (evaluation only; subnoise/quant.py)
            for mod in self.modules():
                if isinstance(mod, nn.MultiheadAttention):
                    mod.fake_quant_attn = cfg.fake_quant_attn

    def n_ant(self) -> int:
        c = self.cfg
        per = (2 if c.input_norm == "running" else 1) + (2 if c.input_repr != "mag" else 0) + \
            (1 if getattr(c, "short_win", 0) > 0 else 0)
        return max(1, c.in_channels // per)

    def _coherent(self, spec):
        """[B, n_ant x (nn + 2), T, F] -> [B, n_ant x (nn + k), T, F]: each antenna's (Re, Im) through the bank."""
        per = spec.shape[1] // self.n_ant()
        parts = []
        for a in range(self.n_ant()):
            x = spec[:, a * per:(a + 1) * per]
            parts += [x[:, :per - 2], self.coh(x[:, per - 2], x[:, per - 1])]
        return torch.cat(parts, 1)

    @property
    def stream_ready(self) -> bool:
        """Each output frame independent of the window around it (beyond the receptive field)."""
        c = self.cfg
        if c.encoder in ("tcn", "gru"):
            return c.input_norm == "running" and c.frontend_norm == "batch" and c.pos_enc != "abs"
        return c.input_norm == "running" and c.frontend_norm == "batch" and c.pos_enc != "abs" and c.attn_left > 0

    def receptive_field(self) -> tuple[int, int]:
        """(past, future) output frames a frame depends on (front end +-2, each block band + conv k // 2)."""
        c = self.cfg
        if c.encoder == "tcn":
            r = sum(tcn_rights(c))                                   # the look-ahead the blocks apply
            return 2 + sum((c.tcn_kernel - 1) * 2 ** i for i in range(c.tcn_blocks)) - r, 2 + r
        if c.encoder == "gru":
            return 10 ** 9, 2                                        # unbounded history
        k = c.conv_kernel // 2
        b = (c.coh_taps // 2 + 1) // 2 + 1 if c.coh_bank > 0 else 0   # the bank's half-length in output frames
        past = future = 2 + b
        for r in layer_rates(c):                 # a rate-r block: its band and conv in its own frames, + the pair
            past += r * (-(-c.attn_left // r) + k) + r - 1
            future += r * (-(-c.attn_right // r) + k) + r - 1
        return past, future

    def _band(self, t: int, device, rate: int = 1):
        c = self.cfg
        if c.attn_left <= 0:
            return None
        pos = torch.arange(t, device=device)
        off = pos[None, :] - pos[:, None]
        left, right = -(-c.attn_left // rate), -(-c.attn_right // rate)      # ceil: in the block's own frames
        allowed = (off >= -left) & (off <= right)
        return torch.zeros(t, t, device=device).masked_fill(~allowed, float("-inf"))

    def _band_flex(self, rate: int = 1):
        """The FlexAttention path's band for a block at `rate`: ("flex", left, right) as _band's, or ("flex",)."""
        c = self.cfg
        if c.attn_left <= 0:
            return ("flex",)
        return ("flex", -(-c.attn_left // rate), -(-c.attn_right // rate))

    @staticmethod
    def output_lengths(in_frames: torch.Tensor) -> torch.Tensor:
        return torch.div(in_frames - 1, 2, rounding_mode="floor") + 1

    def forward(self, spec: torch.Tensor, lengths: torch.Tensor | None = None, return_aux: bool = False,
                edges: tuple[bool, bool] = (True, True), return_elem: bool = False, return_trunc: bool = False,
                return_join: bool = False):
        """end_pad: appends the past-the-end frames when the input's end is real (edges[1]), drops their outputs."""
        K = getattr(self.cfg, "end_pad", 0)
        if K <= 0 or not edges[1]:
            return self._forward(spec, lengths, return_aux, edges, return_elem, return_trunc, return_join)
        B, C, T, F_ = spec.shape
        L = lengths if lengths is not None else torch.full((B,), T, dtype=torch.long, device=spec.device)
        x = torch.cat([spec, spec.new_zeros(B, C, K, F_)], 2)
        if self.cfg.input_norm == "running":           # per antenna [L, gain(, ...)]: hold the gain channel
            per = C // self.n_ant()
            idx = (L - 1).clamp(min=0).to(spec.device)
            last = spec[torch.arange(B, device=spec.device), :, idx]          # [B, C, F]
            pos = torch.arange(T + K, device=spec.device)[None]
            inpad = (pos >= L[:, None]) & (pos < L[:, None] + K)              # [B, T+K]
            for a in range(self.n_ant()):
                g = a * per + 1
                x[:, g] = torch.where(inpad[..., None], last[:, g][:, None, :], x[:, g])
            for a in range(self.n_ant()):
                ch = a * per
                x[:, ch] = torch.where(inpad[..., None], torch.zeros_like(x[:, ch]), x[:, ch])
        elif lengths is not None:
            raise ValueError("end_pad with lengths needs input_norm running")
        out = self._forward(x, None if lengths is None else L + K, return_aux, edges, return_elem, return_trunc,
                            return_join)
        Tq = int(self.output_lengths(torch.tensor(T)))
        cut = lambda y: y[:, :Tq] if torch.is_tensor(y) and y.dim() >= 2 and y.shape[1] == Tq + K // 2 else y  # noqa: E731
        return tuple(cut(y) for y in out) if isinstance(out, tuple) else cut(out)

    def _forward(self, spec: torch.Tensor, lengths: torch.Tensor | None = None, return_aux: bool = False,
                 edges: tuple[bool, bool] = (True, True), return_elem: bool = False, return_trunc: bool = False,
                 return_join: bool = False):
        """spec [B, C, T, F] -> log_probs [B, T', classes]. `lengths` = valid input frames.
        return_aux (aux_heads only): (log_probs, key-down logit [B, T'], SNR500 / 10 [B, T']).
        edges (edge_taper only): whether the input's (start, end) are the stream's real edges; a crop of a
        stream passes False for a cut side."""
        if self.cfg.coh_bank > 0:
            spec = self._coherent(spec)
        x = self.input_norm(self.input_projection(self.frontend(spec)))
        if self.cfg.pos_enc == "abs":
            x = x + sinusoidal_pe(x.shape[1], x.shape[2], x.device, x.dtype)[None]
        t = x.shape[1]
        pos = torch.arange(t, device=x.device)
        out_len = self.output_lengths(lengths) if lengths is not None else None
        if self.cfg.edge_taper > 0:
            e = float(self.cfg.edge_taper)
            last = (out_len[:, None] - 1) if out_len is not None else torch.full((1, 1), t - 1, device=x.device)
            start = (1 - pos / e).clamp(min=0)[None].expand(last.shape[0], t) * float(edges[0])
            end = (1 - (last - pos[None]) / e).clamp(min=0, max=1) * float(edges[1])
            end = end.masked_fill(pos[None] > last, 0.0)
            x = x + start[..., None] * self.edge[0] + end[..., None] * self.edge[1]
        x = self.input_dropout(x)
        pad_mask = None
        if out_len is not None:
            pad_mask = pos[None] >= out_len[:, None]
        if getattr(self, "use_flex", False) and self.cfg.encoder == "conformer":
            for block in self.encoder:
                x = block(x, pad_mask, self._band_flex(getattr(block, "rate", 1)))
        else:
            band = self._band(t, x.device)
            for block in self.encoder:
                r = getattr(block, "rate", 1)
                x = block(x, pad_mask, band if r == 1 else self._band(-(-t // r), x.device, r))
        h = self.output_norm(x)
        lp = F.log_softmax(self.classifier(h), dim=-1)
        if return_aux:
            out = (lp, self.aux_key(h).squeeze(-1), self.aux_snr(h).squeeze(-1))
            if return_elem:     # elem_head: + element log-probs [B, T', N_ELEM]
                out = out + (F.log_softmax(self.aux_elem(h), dim=-1),)
            if return_trunc:    # trunc_head: + word-completeness logits [B, T', 2] (start, end truncated)
                out = out + (self.aux_trunc(h),)
            if return_join:     # join_head: + run-together logit [B, T']
                out = out + (self.aux_join(h).squeeze(-1),)
            return out
        return lp
