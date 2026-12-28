"""8-bit emulation (fake quantisation) of the matrix layers, to measure the accuracy an int8 kernel would cost
before writing one.

Which layers: every nn.Linear and every pointwise nn.Conv1d (kernel 1, groups 1), and the attention's QKV
projection (nn.MultiheadAttention.in_proj_weight, applied by model._in_proj): the conformer's feed-forward,
attention projections, the conv module's pointwise layers, the input projection and the classifier. Attention's
QK / AV products, the depthwise convolution, the front end's 2-D convolutions and the norms stay float (as an int8
kernel would keep them).

- weights: symmetric per output channel, round(w / s) in [-127, 127], s = max|w| / 127 (done once, in place);
- activations (act_bits > 0): symmetric per frame vector (the layer's input over its features), dynamic, the same
  rounding -- what a kernel quantising each frame's input row before an int8 dot product computes.
ModelConfig.fake_quant_act (bits) turns the activation emulation on at construction; scripts/quant_ckpt.py writes
a checkpoint with quantised weights and that flag, so every evaluation script measures it unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_weight_(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """In place: per output channel (dim 0) symmetric. Returns w."""
    q = 2 ** (bits - 1) - 1
    flat = w.data.reshape(w.shape[0], -1)
    s = flat.abs().amax(1, keepdim=True).clamp(min=1e-12) / q
    flat.copy_(torch.round(flat / s).clamp(-q, q) * s)
    return w


def fake_quant_rows(x: torch.Tensor, dim: int, bits: int) -> torch.Tensor:
    """Symmetric dynamic quantisation of x along `dim` (each vector its own scale)."""
    q = 2 ** (bits - 1) - 1
    s = x.detach().abs().amax(dim, keepdim=True).clamp(min=1e-12) / q
    return torch.round(x / s).clamp(-q, q) * s


def _matrix_layers(model: nn.Module):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            yield name, mod
        elif isinstance(mod, nn.Conv1d) and mod.kernel_size == (1,) and mod.groups == 1:
            yield name, mod


def quantize_weights_(model: nn.Module, bits: int = 8) -> int:
    n = 0
    with torch.no_grad():
        for _, mod in _matrix_layers(model):
            quantize_weight_(mod.weight, bits)
            n += 1
        for mod in model.modules():            # the attention's QKV projection (a bare parameter, model._in_proj)
            if isinstance(mod, nn.MultiheadAttention) and mod.in_proj_weight is not None:
                quantize_weight_(mod.in_proj_weight, bits)
                n += 1
    return n


def apply_act_quant(model: nn.Module, bits: int = 8) -> int:
    """Wrap the matrix layers' forward: the input quantised per frame vector first."""
    n = 0
    for _, mod in _matrix_layers(model):
        if isinstance(mod, nn.Linear):
            def fwd(x, m=mod):
                return F.linear(fake_quant_rows(x, -1, bits), m.weight, m.bias)
        else:
            def fwd(x, m=mod):      # [B, C, T]: each frame's C features
                return m._conv_forward(fake_quant_rows(x, 1, bits), m.weight, m.bias)
        mod.forward = fwd
        n += 1
    for mod in model.modules():                # QKV: model._in_proj reads this
        if isinstance(mod, nn.MultiheadAttention):
            mod.fake_quant_bits = bits
            n += 1
    return n
