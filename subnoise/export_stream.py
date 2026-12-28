"""Blob v2 for the streaming kernel (engine/kernel/stream, docs/STREAMING_KERNEL.md): a stream-ready NarrowConformer.

Layout (little endian): b"DCWS", int32 version 2, int32 header[16] = (d, ff, heads, layers, conv_k, attn_left,
attn_right, rel_max, in_ch, c1, c2, n_classes, n_aux, n_freq, 0, multirate), then the tensors below in this order,
each as int32 element count + float32 data. BatchNorm is folded into the front end's convolutions (eval statistics).
n_aux: auxiliary logits after the classes, 0, 1 (key-down) or 4 (key-down, word truncated at its start / end,
run together; a model without one of the latter two heads gets bias -30 there: never). The kernel returns the
key-down logit as before and the rest through dcws_push_multi_aux (docs/DECODER_OUTPUT_CONTRACT.md).

    python -I -m subnoise.export_stream checkpoints/run13_s4/best.pt /tmp/run13_s4.dcws
"""
from __future__ import annotations

import struct
import sys

import numpy as np
import torch

from .model import NarrowConformer

MAGIC, VERSION = b"DCWS", 2


def check_contract(m: NarrowConformer) -> None:
    c = m.cfg
    need = dict(encoder="conformer", input_norm="running", input_repr="mag", frontend_norm="batch", edge_taper=0, end_pad=0, short_win=0, coh_bank=0,
                n_freq_bins=3, output_time_stride=2)
    for k, v in need.items():
        if getattr(c, k, v) != v:
            raise ValueError(f"the streaming kernel implements {k}={v!r}; this model has {getattr(c, k)!r}")
    if c.pos_enc == "abs" or c.attn_left <= 0:
        raise ValueError("the streaming kernel needs no absolute position encoding and a banded attention")
    if c.in_channels != 2:
        raise ValueError("the streaming kernel takes one antenna (2 input channels: level-normalised bins, gain)")
    if c.d_model % c.n_heads or c.conv_kernel % 2 == 0:
        raise ValueError("width must divide into heads; odd conv kernel")


def tensors(m: NarrowConformer) -> list[np.ndarray]:
    check_contract(m)
    sd = {k: v.detach().double().numpy() for k, v in m.state_dict().items()}
    out: list[np.ndarray] = []
    put = out.append
    for conv, bn in (("conv1", "norm1"), ("conv2", "norm2")):
        w = sd[f"frontend.{conv}.weight"]
        s = sd[f"frontend.{bn}.weight"] / np.sqrt(sd[f"frontend.{bn}.running_var"] + m.frontend.norm1.eps)
        put(w * s[:, None, None, None])
        put(sd[f"frontend.{bn}.bias"] - sd[f"frontend.{bn}.running_mean"] * s)
    for k in ("input_projection.weight", "input_projection.bias", "input_norm.weight", "input_norm.bias"):
        put(sd[k])
    rel = m.cfg.pos_enc == "rel"
    from .model import layer_rates
    rates = layer_rates(m.cfg)
    multirate = any(r != 1 for r in rates)
    for i in range(m.cfg.n_layers):
        p = f"encoder.{i}."
        if multirate:                    # header slot 15 set: per layer its rate (+ the pair projection)
            put(np.array([float(rates[i])]))
            if rates[i] != 1:
                put(sd[p + "down.weight"])
                put(sd[p + "down.bias"])
                p += "block."
        for f in ("ffn1",):
            for k in ("norm.weight", "norm.bias", "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"):
                put(sd[p + f + "." + k])
        for k in ("attn_norm.weight", "attn_norm.bias", "self_attn.in_proj_weight", "self_attn.in_proj_bias",
                  "self_attn.out_proj.weight", "self_attn.out_proj.bias"):
            put(sd[p + k])
        put(sd[p + "rel_bias"] if rel else np.zeros((m.cfg.n_heads, 1)))
        for k in ("norm.weight", "norm.bias", "pointwise_in.weight", "pointwise_in.bias", "depthwise.weight",
                  "depthwise.bias", "pointwise_out.weight", "pointwise_out.bias"):
            put(sd[p + "conv_module." + k])
        for k in ("norm.weight", "norm.bias", "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"):
            put(sd[p + "ffn2." + k])
        put(sd[p + "final_norm.weight"])
        put(sd[p + "final_norm.bias"])
    for k in ("output_norm.weight", "output_norm.bias", "classifier.weight", "classifier.bias"):
        put(sd[k])
    if n_aux(m.cfg) == 1:
        put(sd["aux_key.weight"])
        put(sd["aux_key.bias"])
    elif n_aux(m.cfg) == 4:
        d = m.cfg.d_model
        w = [sd["aux_key.weight"]]
        b = [sd["aux_key.bias"]]
        if getattr(m.cfg, "trunc_head", False):
            w.append(sd["aux_trunc.weight"]); b.append(sd["aux_trunc.bias"])
        else:
            w.append(np.zeros((2, d))); b.append(np.full(2, -30.0))
        if getattr(m.cfg, "join_head", False):
            w.append(sd["aux_join.weight"]); b.append(sd["aux_join.bias"])
        else:
            w.append(np.zeros((1, d))); b.append(np.full(1, -30.0))
        put(np.concatenate(w, 0))
        put(np.concatenate(b, 0))
    return out


def n_aux(c) -> int:
    """Auxiliary logits in the blob: 0, 1 (key-down) or 4 (+ truncated start / end, run together)."""
    if not c.aux_heads:
        return 0
    return 4 if getattr(c, "trunc_head", False) or getattr(c, "join_head", False) else 1


def export(m: NarrowConformer, path: str) -> None:
    from .model import layer_rates
    m = m.eval()
    c = m.cfg
    c1, c2 = c.frontend_channels
    hdr = [c.d_model, c.ff_dim, c.n_heads, c.n_layers, c.conv_kernel, c.attn_left, c.attn_right,
           c.rel_max if c.pos_enc == "rel" else 0, c.in_channels, c1, c2, c.num_classes, n_aux(c),
           c.n_freq_bins, 0, int(any(r != 1 for r in layer_rates(c)))]
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<i", VERSION) + struct.pack("<16i", *hdr))
        for t in tensors(m):
            a = np.ascontiguousarray(t, np.float32).reshape(-1)
            f.write(struct.pack("<i", a.size) + a.tobytes())


def load_ckpt(path: str) -> NarrowConformer:
    from .config import ModelConfig
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = NarrowConformer(ModelConfig(**{k: v for k, v in ck.get("cfg", {}).items()
                                       if k in ModelConfig.__dataclass_fields__}))
    m.load_state_dict(ck["model"])
    return m.eval()


if __name__ == "__main__":
    export(load_ckpt(sys.argv[1]), sys.argv[2])
