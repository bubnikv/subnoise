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

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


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
        self.ffn1 = FeedForward(d, cfg.ff_dim, cfg.dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.conv_module = ConvModule(d, cfg.conv_kernel, cfg.dropout)
        self.ffn2 = FeedForward(d, cfg.ff_dim, cfg.dropout)
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None):
        x = x + 0.5 * self.ffn1(x)
        y = self.attn_norm(x).transpose(0, 1)  # MHA is seq-first in the reference
        y, _ = self.self_attn(y, y, y, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.attn_dropout(y.transpose(0, 1))
        x = x + self.conv_module(x, pad_mask)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class Frontend(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c1, c2 = cfg.frontend_channels
        g1, g2 = cfg.frontend_groups
        self.conv1 = nn.Conv2d(cfg.in_channels, c1, 3, stride=(2, 2), padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g1, c1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=(1, 2), padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g2, c2)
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
        self.frontend = Frontend(cfg)
        self.input_projection = nn.Linear(self.frontend.out_dim, cfg.d_model)
        self.input_norm = nn.LayerNorm(cfg.d_model)
        self.input_dropout = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList([ConformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.output_norm = nn.LayerNorm(cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.num_classes)
        if cfg.aux_heads:
            self.aux_key = nn.Linear(cfg.d_model, 1)
            self.aux_snr = nn.Linear(cfg.d_model, 1)

    @staticmethod
    def output_lengths(in_frames: torch.Tensor) -> torch.Tensor:
        return torch.div(in_frames - 1, 2, rounding_mode="floor") + 1

    def forward(self, spec: torch.Tensor, lengths: torch.Tensor | None = None, return_aux: bool = False):
        """spec [B, C, T, F] -> log_probs [B, T', classes]. `lengths` = valid input frames.
        return_aux (aux_heads only): (log_probs, key-down logit [B, T'], SNR500 / 10 [B, T'])."""
        x = self.input_norm(self.input_projection(self.frontend(spec)))
        x = x + sinusoidal_pe(x.shape[1], x.shape[2], x.device, x.dtype)[None]
        x = self.input_dropout(x)
        pad_mask = None
        if lengths is not None:
            out_len = self.output_lengths(lengths)
            pad_mask = torch.arange(x.shape[1], device=x.device)[None] >= out_len[:, None]
        for block in self.encoder:
            x = block(x, pad_mask)
        h = self.output_norm(x)
        lp = F.log_softmax(self.classifier(h), dim=-1)
        if return_aux:
            return lp, self.aux_key(h).squeeze(-1), self.aux_snr(h).squeeze(-1)
        return lp
