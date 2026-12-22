"""Model and feature parity with deepcw-engine (skipped if the reference is not present)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

REF = Path(os.environ.get("DEEPCW_ENGINE", Path(__file__).resolve().parents[1] / "ref/deepcw-engine"))
pytestmark = pytest.mark.skipif(not (REF / "model_narrow.onnx").exists(), reason="deepcw-engine not available")


def _ref_module():
    spec = importlib.util.spec_from_file_location("deepcw_ref", REF / "examples/python/decode_morse.py")
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["deepcw_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_features_match_reference():
    from subnoise.config import FeatureConfig
    from subnoise.features import audio_to_features
    import json
    ref = _ref_module()
    meta = json.loads((REF / "model_narrow.onnx.json").read_text())
    audio = np.random.default_rng(0).standard_normal(3200 * 5).astype(np.float32) * 0.1
    audio += 0.3 * np.sin(2 * np.pi * 800 * np.arange(audio.size) / 3200).astype(np.float32)
    a = ref.audio_to_spectrogram(audio, meta)[0]
    b = audio_to_features(audio, FeatureConfig())
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


def test_model_matches_onnx():
    import onnxruntime as ort
    from subnoise.onnx_io import load_reference_onnx
    model = load_reference_onnx(REF / "model_narrow.onnx", emulate_qdq=True)
    sess = ort.InferenceSession(str(REF / "model_narrow.onnx"), providers=["CPUExecutionProvider"])
    x = np.abs(np.random.default_rng(1).standard_normal((2, 1, 801, 3))).astype(np.float32)
    ref = sess.run(["log_probs"], {"spectrogram": x})[0]
    with torch.no_grad():
        out = model(torch.from_numpy(x)).numpy()
    assert np.abs(out - ref).max() < 1e-3
