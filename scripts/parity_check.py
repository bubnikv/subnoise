"""Verify NarrowConformer == deepcw-engine model_narrow.onnx (weights imported, outputs compared)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subnoise.config import FeatureConfig  # noqa: E402
from subnoise.features import audio_to_features  # noqa: E402
from subnoise.onnx_io import load_reference_onnx  # noqa: E402
from subnoise.sim.scene import SceneConfig, render_scene  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", default=str(Path(__file__).resolve().parents[1] / "ref/deepcw-engine/model_narrow.onnx"))
args = ap.parse_args()

model = load_reference_onnx(args.onnx)
model_q = load_reference_onnx(args.onnx, emulate_qdq=True)
print("params:", sum(p.numel() for p in model.parameters()))
sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

rng = np.random.default_rng(0)
cfg = FeatureConfig()
worst = 0.0
for seed in range(4):
    scene = render_scene(SceneConfig(duration_s=8.0 + 2 * seed), np.random.default_rng(seed))
    spec = audio_to_features(scene.audio[:1], cfg)[None]  # [1,1,T,3]
    ref = sess.run(["log_probs"], {"spectrogram": spec})[0]
    with torch.no_grad():
        out = model(torch.from_numpy(spec)).numpy()
        out_q = model_q(torch.from_numpy(spec)).numpy()
    # Reference quantises frontend activations (QDQ uint8); model_q emulates it exactly.
    err = np.abs(out_q - ref).max()
    print(f"   float model (no QDQ) max|diff|={np.abs(out - ref).max():.4f}")
    agree = (out.argmax(-1) == ref.argmax(-1)).mean()
    worst = max(worst, err)
    print(f"seed {seed}: T={spec.shape[2]} out={out.shape} max|diff|={err:.4f} argmax agreement={agree:.4f}  text={scene.target_text!r}")
print("worst max|diff|:", worst)
