"""Validation gate for the external-decoder adapters: each must reproduce its project's own decoder.

DeepCW: subnoise.eval.external.DeepCWOnnx in "native" mode = e04's examples/python/decode_morse.py (the reference
in ref/deepcw-engine, MIT), on synthetic WAVs at 8 kHz (weak, at an off-centre pitch)."""
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from subnoise.eval.external import make
from subnoise.eval.overs import envelope

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "ref/deepcw-engine"


def wav(path, text, wpm, pitch, snr_db, seed, fs=8000):
    rng = np.random.default_rng(seed)
    env = envelope(text, wpm, 0.05, 1.0, 5.0, rng, fs)
    t = np.arange(env.size) / fs
    x = np.sqrt(2000 * 10 ** (snr_db / 10) / fs) * env * np.cos(2 * np.pi * pitch * t) + rng.standard_normal(env.size)
    x = np.clip(x / np.abs(x).max() * 0.5, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(fs)
        w.writeframes((x * 32767).astype("<i2").tobytes())


@pytest.mark.skipif(not (REF / "model.onnx").exists(), reason="needs ref/deepcw-engine (git submodule)")
def test_deepcw_standard_matches_upstream(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import decode_wav as dw
    ad = make(f"deepcw:{REF / 'model.onnx'}:native")
    cases = [("CQ TEST OK1IAK OK1IAK", 25, 650, 0, 1), ("5NN 001 TU", 18, 930, -4, 2), ("R R 73 GL", 32, 520, 6, 3)]
    for i, (text, wpm, pitch, snr, seed) in enumerate(cases):
        f = tmp_path / f"{i}.wav"
        wav(f, text, wpm, pitch, snr, seed)
        x, fs = dw.read_wav(str(f))
        assert ad.decode(x, fs).strip() == _decode_upstream(f), text


def _decode_upstream(f):
    r = subprocess.run([sys.executable, "-I", "decode_morse.py", "--model", "../../model.onnx", "--metadata",
                        "../../model.onnx.json", "--wav", str(f)], cwd=REF / "examples/python", capture_output=True,
                       text=True, check=True)
    return r.stdout.strip()


CWF = Path("/mnt/data/subnoise/models/cwformer-master/web")


@pytest.mark.skipif(not (CWF / "int8.onnx").exists() or not (CWF / "initial.bin").exists(),
                    reason="needs CWformer's web model (/mnt/data/subnoise/models)")
def test_cwformer_web_receiver_decodes(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import decode_wav as dw
    ad = make("cwformer:")
    f = tmp_path / "c.wav"
    wav(f, "CQ TEST OK1IAK", 22, 700, 10, 7)
    x, fs = dw.read_wav(str(f))
    assert "OK1IAK" in ad.decode(x, fs).replace(" ", "")
