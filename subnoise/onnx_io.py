"""Import weights from the reference deepcw-engine ONNX, and export our model to ONNX."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import Metadata, ModelConfig
from .model import NarrowConformer


def load_reference_onnx(path: str | Path, emulate_qdq: bool = False) -> NarrowConformer:
    """Build a NarrowConformer and load the weights of deepcw-engine `model_narrow.onnx`."""
    import onnx
    from onnx import numpy_helper

    g = onnx.load(str(path)).graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    sd: dict[str, np.ndarray] = {k: v for k, v in init.items() if "." in k and not k.startswith("val_")}

    # Anonymous MatMul weights: name them by the bias Add that consumes the MatMul output.
    consumers: dict[str, list] = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    for n in g.node:
        if n.op_type == "MatMul" and n.input[1] in init:
            add = next(c for c in consumers[n.output[0]] if c.op_type == "Add")
            bias = next(i for i in add.input if i in init and i.endswith("bias"))
            w = init[n.input[1]].T
            if bias.endswith("in_proj_bias"):
                sd[bias.replace("in_proj_bias", "in_proj_weight")] = w
            else:
                sd[bias[: -len("bias")] + "weight"] = w

    # Frontend: QDQ int8 conv weights, GroupNorm decomposed into InstanceNorm + Mul + Add.
    for i in (0, 1):
        q = init[f"frontend_qdq_{i}_weight_int8"].astype(np.float32)
        s = init[f"frontend_qdq_{i}_weight_scale"].astype(np.float32)
        z = init[f"frontend_qdq_{i}_weight_zero_point"].astype(np.float32)
        sd[f"frontend.conv{i + 1}.weight"] = (q - z[:, None, None, None]) * s[:, None, None, None]
    gn = [n for n in g.node if n.op_type == "InstanceNormalization"]
    for i, n in enumerate(gn):
        reshape = consumers[n.output[0]][0]
        mul = consumers[reshape.output[0]][0]
        add = consumers[mul.output[0]][0]
        sd[f"frontend.norm{i + 1}.weight"] = init[mul.input[1]].reshape(-1)
        sd[f"frontend.norm{i + 1}.bias"] = init[add.input[1]].reshape(-1)

    model = NarrowConformer(ModelConfig(dropout=0.0))
    if emulate_qdq:
        model.frontend.act_scales = tuple(float(init[f"frontend_qdq_{i}_input_scale"]) for i in (0, 1))
    tensors = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weight import mismatch: missing={missing} unexpected={unexpected}")
    return model.eval()


def export_onnx(model: NarrowConformer, path: str | Path, meta: Metadata | None = None, frames: int = 800) -> None:
    model = model.eval()
    c = model.cfg.in_channels
    dummy = torch.zeros(1, c, frames, model.cfg.n_freq_bins)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["spectrogram"],
        output_names=["log_probs"],
        dynamic_axes={"spectrogram": {0: "batch", 2: "time"}, "log_probs": {0: "batch", 1: "time_out"}},
        opset_version=18,
        dynamo=False,
    )
    meta = meta or Metadata(model=model.cfg)
    Path(str(path) + ".json").write_text(json.dumps(meta.to_json(), indent=2))
