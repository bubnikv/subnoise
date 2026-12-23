"""The ported stitcher against e04's own decode_morse.py (skipped without ref/deepcw-engine)."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REF = Path(os.environ.get("DEEPCW_ENGINE", Path(__file__).resolve().parents[1] / "ref/deepcw-engine"))
pytestmark = pytest.mark.skipif(not (REF / "model_narrow.onnx").exists(), reason="deepcw-engine not available")


def _upstream():
    spec = importlib.util.spec_from_file_location("deepcw_ref", REF / "examples/python/decode_morse.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["deepcw_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_port_matches_upstream_decoder():
    from subnoise.decode import edit_distance
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.eval.overs import Condition, render_over, snr500_amplitude
    from subnoise.eval.stitch import StitchCfg
    from subnoise.features import stft_magnitude
    from subnoise.onnx_io import load_reference_onnx
    up = _upstream()
    meta = json.loads((REF / "model_narrow.onnx.json").read_text())
    c = Condition("t", "t", wpm=22, offset_hz=0.0)          # on the centre bin: re-centring stays put
    overs = [render_over(c, 900 + s) for s in range(10)]
    audios = [(snr500_amplitude(8.0) * o.signal + o.noise).astype(np.float32) for o in overs]
    want = []
    for a in audios:
        d = up.Decoder(REF / "model_narrow.onnx", meta)
        out, end = "", int(up.MIN_PENDING_SECONDS * 3200)
        while end < len(a):
            out += d.step(a, end)
            end += int(up.STEP_SECONDS * 3200)
        want.append(" ".join((out + d.finalize(a)).split()))
    dec = Decoder(load_reference_onnx(REF / "model_narrow.onnx", emulate_qdq=True), device="cpu",
                  stitch=StitchCfg(left_s=4.0, guard_s=2.0, step_s=1.0))
    got = [" ".join(t.split()) for t in dec.decode_many([stft_magnitude(a, WIDE) for a in audios])]
    dist = sum(edit_distance(g, w) for g, w in zip(got, want))
    n = sum(len(w) for w in want)
    assert sum(g == w for g, w in zip(got, want)) >= 8, list(zip(got, want))
    assert dist / n < 0.01, (dist, n)
