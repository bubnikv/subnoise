"""Export a subnoise NarrowConformer checkpoint to the DeepCW narrow fused kernel's weight blob
(engine/src/engine/deepcw_narrow_fused.*, format of engine/tools/deepcw_narrow_extract.py).

The kernel is fixed to DeepCW v2 narrow's shape (d 64, 4 heads, FFN 128, 3 layers, 42 classes), so only
models of that shape export. The front end goes in as fp32 (fe*.wf: the kernel then skips its uint8 QDQ),
since our models train without quantisation. The key-state head (aux_heads models) goes into the
classifier's first padding column (aux.key.*: free); the SNR head is not exported.
The blob's 64-character source field holds the checkpoint's sha256; load it with verify off.

    python -m subnoise.export_blob checkpoints/run5a/best.pt run5a.dcwn
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig
from .model import NarrowConformer

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("deepcw_narrow_extract", ROOT / "engine/tools/deepcw_narrow_extract.py")
_ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex)
write_blob = _ex.write_blob

KERNEL_SHAPE = dict(d_model=64, n_heads=4, ff_dim=128, n_layers=3, num_classes=42,
                    frontend_channels=(12, 24), frontend_groups=(6, 8))


def load_checkpoint(path: str | Path) -> NarrowConformer:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**{k: v for k, v in ck["cfg"].items() if k in ModelConfig.__dataclass_fields__})
    m = NarrowConformer(cfg)
    m.load_state_dict(ck["model"])
    return m.eval()


def blob_tensors(m: NarrowConformer) -> list[tuple[str, np.ndarray]]:
    cfg = m.cfg
    for k, v in KERNEL_SHAPE.items():
        if tuple(np.atleast_1d(getattr(cfg, k))) != tuple(np.atleast_1d(v)):
            raise ValueError(f"the fused kernel is fixed to {k}={v}; this model has {getattr(cfg, k)}")
    if cfg.in_channels != 1:
        raise ValueError("the fused kernel takes one antenna")
    # The window kernel runs e04's graph only: refuse every option it does not implement (CODEX review
    # 2026-12-24: BatchNorm was written as a GroupNorm affine, relative bias / band / taper silently dropped).
    contract = dict(layer_rates="", encoder="conformer", input_norm="window", input_repr="mag", frontend_norm="group", pos_enc="abs", attn_left=0,
                    attn_right=0, edge_taper=0, conv_kernel=15, coh_bank=0, n_freq_bins=3, output_time_stride=2)
    for k, v in contract.items():
        if getattr(cfg, k, v) != v:
            raise ValueError(f"the window kernel implements {k}={v!r}; this model has {getattr(cfg, k)!r} "
                             "(a stream-ready model needs the streaming kernel, docs/STREAMING_KERNEL.md)")
    sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
    out: list[tuple[str, np.ndarray]] = []

    def put(name, a):
        out.append((name, np.ascontiguousarray(a, np.float32)))

    for i, (conv, norm, groups) in enumerate((("conv1", "norm1", 6), ("conv2", "norm2", 8))):
        put(f"fe{i}.wf", sd[f"frontend.{conv}.weight"])
        put(f"fe{i}.gn_scale", np.ones(groups))      # nn.GroupNorm = the ONNX form with a unit group affine
        put(f"fe{i}.gn_bias", np.zeros(groups))
        put(f"fe{i}.gamma", sd[f"frontend.{norm}.weight"])
        put(f"fe{i}.beta", sd[f"frontend.{norm}.bias"])
    put("proj.w", sd["input_projection.weight"].T)
    put("proj.b", sd["input_projection.bias"])
    put("proj_norm.g", sd["input_norm.weight"])
    put("proj_norm.b", sd["input_norm.bias"])
    d = cfg.d_model
    put("pe.freq", np.exp(np.arange(0, d, 2, dtype=np.float32) * np.float32(-math.log(10000.0) / d)))
    for l in range(cfg.n_layers):
        e, k = f"encoder.{l}", f"l{l}"
        for ffn in ("ffn1", "ffn2"):
            put(f"{k}.{ffn}.norm.g", sd[f"{e}.{ffn}.norm.weight"])
            put(f"{k}.{ffn}.norm.b", sd[f"{e}.{ffn}.norm.bias"])
            put(f"{k}.{ffn}.w1", sd[f"{e}.{ffn}.linear1.weight"].T)
            put(f"{k}.{ffn}.b1", sd[f"{e}.{ffn}.linear1.bias"])
            put(f"{k}.{ffn}.w2", sd[f"{e}.{ffn}.linear2.weight"].T)
            put(f"{k}.{ffn}.b2", sd[f"{e}.{ffn}.linear2.bias"])
        put(f"{k}.attn_norm.g", sd[f"{e}.attn_norm.weight"])
        put(f"{k}.attn_norm.b", sd[f"{e}.attn_norm.bias"])
        put(f"{k}.qkv.w", sd[f"{e}.self_attn.in_proj_weight"].T)
        put(f"{k}.qkv.b", sd[f"{e}.self_attn.in_proj_bias"])
        put(f"{k}.out.w", sd[f"{e}.self_attn.out_proj.weight"].T)
        put(f"{k}.out.b", sd[f"{e}.self_attn.out_proj.bias"])
        c = f"{e}.conv_module."
        put(f"{k}.conv.norm.g", sd[c + "norm.weight"])
        put(f"{k}.conv.norm.b", sd[c + "norm.bias"])
        put(f"{k}.pw_in.w", sd[c + "pointwise_in.weight"][:, :, 0].T)
        put(f"{k}.pw_in.b", sd[c + "pointwise_in.bias"])
        put(f"{k}.dw.w", sd[c + "depthwise.weight"][:, 0, :].T)
        put(f"{k}.dw.b", sd[c + "depthwise.bias"])
        put(f"{k}.pw_out.w", sd[c + "pointwise_out.weight"][:, :, 0].T)
        put(f"{k}.pw_out.b", sd[c + "pointwise_out.bias"])
        put(f"{k}.final_norm.g", sd[f"{e}.final_norm.weight"])
        put(f"{k}.final_norm.b", sd[f"{e}.final_norm.bias"])
    put("out_norm.g", sd["output_norm.weight"])
    put("out_norm.b", sd["output_norm.bias"])
    put("cls.w", sd["classifier.weight"].T)
    put("cls.b", sd["classifier.bias"])
    if "aux_key.weight" in sd:
        put("aux.key.w", sd["aux_key.weight"][0])
        put("aux.key.b", sd["aux_key.bias"])
    return out


def export(ckpt: str | Path, out: str | Path) -> str:
    """-> the blob's sha256."""
    src = hashlib.sha256(Path(ckpt).read_bytes()).hexdigest()
    return write_blob(str(out), blob_tensors(load_checkpoint(ckpt)), src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("out")
    a = ap.parse_args()
    print(f"wrote {a.out}  sha256 {export(a.ckpt, a.out)}")
