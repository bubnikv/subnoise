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
ModelConfig.fake_quant_attn (bits, quant_ckpt.py --attn-bits) also quantises the attention products (attn_int8),
the form a kernel with int8 key / value caches would compute.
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


def fake_quant_rows_asym(x: torch.Tensor, dim: int, bits: int) -> torch.Tensor:
    """Asymmetric dynamic quantisation along `dim`: each vector's [min, max] on 2^bits - 1 steps (x = s a + min, a
    unsigned): what a u8 x s8 dot product (AVX-VNNI vpdpbusd) computes with a per-row offset term min * sum(w)."""
    u = 2 ** bits - 1
    mn = x.detach().amin(dim, keepdim=True)
    s = (x.detach().amax(dim, keepdim=True) - mn).clamp(min=1e-12) / u
    return torch.round((x - mn) / s).clamp(0, u) * s + mn


def _matrix_layers(model: nn.Module, skip: tuple = ()):
    for name, mod in model.named_modules():
        if name in skip:
            continue
        if isinstance(mod, nn.Linear):
            yield name, mod
        elif isinstance(mod, nn.Conv1d) and mod.kernel_size == (1,) and mod.groups == 1:
            yield name, mod


def quantize_weights_(model: nn.Module, bits: int = 8, skip: tuple = ()) -> int:
    n = 0
    with torch.no_grad():
        for _, mod in _matrix_layers(model, skip):
            quantize_weight_(mod.weight, bits)
            n += 1
        for name, mod in model.named_modules():   # the attention's QKV projection (a bare parameter, model._in_proj)
            if isinstance(mod, nn.MultiheadAttention) and mod.in_proj_weight is not None and name not in skip:
                quantize_weight_(mod.in_proj_weight, bits)
                n += 1
    return n


def apply_act_quant(model: nn.Module, bits: int = 8, skip: tuple = (), asym: tuple = ()) -> int:
    """Wrap the matrix layers' forward: the input quantised per frame vector first (layers named in skip stay float;
    layers named in asym quantise asymmetrically, fake_quant_rows_asym)."""
    n = 0
    for name, mod in _matrix_layers(model, skip):
        fq = fake_quant_rows_asym if name in asym else fake_quant_rows
        if isinstance(mod, nn.Linear):
            def fwd(x, m=mod, fq=fq):
                return F.linear(fq(x, -1, bits), m.weight, m.bias)
        else:
            def fwd(x, m=mod, fq=fq):      # [B, C, T]: each frame's C features
                return m._conv_forward(fq(x, 1, bits), m.weight, m.bias)
        mod.forward = fwd
        n += 1
    for name, mod in model.named_modules():    # QKV: model._in_proj reads this
        if isinstance(mod, nn.MultiheadAttention) and name not in skip:
            mod.fake_quant_bits = bits
            n += 1
    return n


def attn_int8(q, k, v, mask, bits: int = 8):
    """Attention with int8 products, as a kernel keeping int8 key / value caches would compute it.
    q, k, v [b, h, t, dh]; mask additive [.., t, t]. Scores: q and k symmetric per vector (each query's / key's dh
    values one scale), the integer dot product rescaled. Softmax in float. Output: v symmetric per key vector (its
    scale s_j); the probabilities times s_j quantised per query row to unsigned [0, 2^bits - 1] (max of the row),
    the integer dot product with the int8 values rescaled."""
    dh = q.shape[-1]
    qq, kq = fake_quant_rows(q, -1, bits), fake_quant_rows(k, -1, bits)
    p = torch.softmax(qq @ kq.transpose(-1, -2) / dh ** 0.5 + mask, dim=-1)
    qmax = 2 ** (bits - 1) - 1
    sv = v.detach().abs().amax(-1, keepdim=True).clamp(min=1e-12) / qmax          # [b, h, t, 1]
    v8 = torch.round(v / sv).clamp(-qmax, qmax)
    pw = p * sv.transpose(-1, -2)                                                 # p_j s_j
    umax = 2 ** bits - 1
    ps = pw.detach().amax(-1, keepdim=True).clamp(min=1e-30) / umax
    return (torch.round(pw / ps).clamp(0, umax) * ps) @ v8


def quantize_model_(model: nn.Module, act_bits: int = 8, attn_bits: int = 0, w_bits: int = 8, skip: tuple = (),
                    asym: tuple = ()) -> int:
    """In place on a built model (e.g. e04 imported from its ONNX, whose front-end QDQ scales a checkpoint would
    lose): the weights as quantize_weights_, the activations as apply_act_quant (act_bits > 0), the attention
    products as attn_int8 (attn_bits > 0) -- what ModelConfig.fake_quant_act / fake_quant_attn do at construction.
    skip: matrix layers (module names; an attention module's name: its QKV) left float, e.g. e04's input_projection
    and classifier (q8m); asym: layers with asymmetric activations (fake_quant_rows_asym)."""
    n = quantize_weights_(model, w_bits, skip)
    if act_bits > 0:
        apply_act_quant(model, act_bits, skip, asym)
    if attn_bits > 0:
        for mod in model.modules():
            if isinstance(mod, nn.MultiheadAttention):
                mod.fake_quant_attn = attn_bits
    return n


def smooth_fold_(model: nn.Module, absmax: dict, alpha: float = 0.5) -> int:
    """SmoothQuant folded into the LayerNorms, in place, float-exact: for each LayerNorm feeding one matrix layer
    only (a conformer block's ffn1 / ffn2 norm -> linear1, attn_norm -> QKV, conv_module.norm -> pointwise_in), the
    per-channel factor s_j = max|x_j|^alpha / max|W_:j|^(1 - alpha) (absmax: the norm's name -> per-channel max |output|
    over calibration data): gamma_j, beta_j / s_j and W_:j * s_j. The quantiser then sees flatter rows."""
    mods = dict(model.named_modules())
    n = 0
    with torch.no_grad():
        for name, amax in absmax.items():
            base = name.rsplit(".", 1)[0]
            if name.endswith("attn_norm"):
                w = mods[base + ".self_attn"].in_proj_weight
            elif name.endswith("conv_module.norm"):
                w = mods[base + ".pointwise_in"].weight
            else:
                w = mods[base + ".linear1"].weight
            w2 = w.data.reshape(w.shape[0], w.shape[1])                    # [out, in] (Conv1d k=1: [out, in, 1])
            wmax = w2.abs().amax(0).clamp(min=1e-8)
            s = (torch.as_tensor(amax, dtype=w.dtype).clamp(min=1e-8) ** alpha / wmax ** (1 - alpha)).clamp(1e-3, 1e3)
            ln = mods[name]
            ln.weight.div_(s)
            ln.bias.div_(s)
            w2.mul_(s[None, :])
            n += 1
    return n


E04_Q8M_SKIP = ("input_projection", "classifier")   # q8m: e04's input projection and classifier stay float


E04_GROUPS = {"ffn_in": ("ffn1.linear1", "ffn2.linear1"), "ffn_out": ("ffn1.linear2", "ffn2.linear2"),
              "qkv": ("self_attn",), "out_proj": ("self_attn.out_proj",), "pw_in": ("conv_module.pointwise_in",),
              "pw_out": ("conv_module.pointwise_out",)}
E04_NORMS = ("ffn1.norm", "ffn2.norm", "attn_norm", "conv_module.norm")


def e04_variant_(model: nn.Module, spec: str, absmax: dict | None = None) -> nn.Module:
    """In place: an int8 emulation variant of an e04-shaped model by name, '+'-joined tokens (runs/offair
    e04int8_preregistered.txt round c): q8 | q8m (base; q8m keeps input_projection and classifier float), then any of
    asym (asymmetric activations for the post-SiLU inputs: ffn linear2, pointwise_out), asymall (everywhere),
    smooth<alpha> (smooth_fold_ with absmax, per-channel max |LayerNorm output| from calibration), f:<group> (that
    E04_GROUPS group float in every block), f:block<b> (block b's matrix layers float). int8 attention products."""
    toks = spec.split("+")
    if toks[0] not in ("q8", "q8m"):
        raise ValueError(f"int8 variant {spec!r}: starts with q8 or q8m")
    nb = len(model.encoder)
    nm = lambda blocks, parts: tuple(f"encoder.{b}.{p}" for b in blocks for p in parts)
    allparts = sum(E04_GROUPS.values(), ())
    skip = tuple(E04_Q8M_SKIP) if toks[0] == "q8m" else ()
    asym: tuple = ()
    for t in toks[1:]:
        if t == "asym":
            asym = nm(range(nb), E04_GROUPS["ffn_out"] + E04_GROUPS["pw_out"])
        elif t == "asymall":
            asym = nm(range(nb), allparts) + tuple(E04_Q8M_SKIP)
        elif t.startswith("smooth"):
            if absmax is None:
                raise ValueError(f"{spec}: smoothing needs calibration (absmax)")
            smooth_fold_(model, absmax, float(t[6:]))
        elif t.startswith("f:block"):
            skip += nm([int(t[7:])], allparts)
        elif t.startswith("f:") and t[2:] in E04_GROUPS:
            skip += nm(range(nb), E04_GROUPS[t[2:]])
        else:
            raise ValueError(f"int8 variant {spec!r}: unknown token {t!r}")
    quantize_model_(model, 8, 8, skip=skip, asym=asym)
    return model
