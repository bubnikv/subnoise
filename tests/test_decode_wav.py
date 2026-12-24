"""scripts/decode_wav.py: a synthetic recording (8 kHz WAV, 650 Hz) decodes like the bench; timed decoding
commits the same text as decode_many."""
import importlib.util
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.eval.decoder import Decoder
from subnoise.eval.overs import envelope
from subnoise.eval.score import payload_errors
from subnoise.eval.stitch import StitchCfg
from subnoise.model import NarrowConformer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("decode_wav", ROOT / "scripts/decode_wav.py")
dw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dw)
CKPT = ROOT / "checkpoints/run5a/best.pt"
TEXT = "CQ TEST DL1ABC DL1ABC TEST"


def write_wav(path, fs=8000, pitch=650.0, snr_db=15.0):
    rng = np.random.default_rng(0)
    env = envelope(TEXT, 25, 0.03, 1.5, 5.0, rng, fs)
    t = np.arange(env.size) / fs
    a = np.sqrt(2000.0 * 10 ** (snr_db / 10) / fs)               # SNR500 against unit white noise
    x = a * env * np.cos(2 * np.pi * pitch * t) + rng.standard_normal(env.size)
    x = np.clip(x / np.abs(x).max() * 0.5, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(fs)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def test_peaks_find_the_pitch(tmp_path):
    write_wav(tmp_path / "a.wav")
    x, fs = dw.read_wav(str(tmp_path / "a.wav"))
    assert fs == 8000 and abs(dw.spectrum_peaks(x, fs, 300, 1500, 1)[0][0] - 650) < 4


@pytest.mark.skipif(not CKPT.exists(), reason="needs checkpoints/run5a")
def test_decodes_a_recording(tmp_path):
    write_wav(tmp_path / "a.wav")
    x, fs = dw.read_wav(str(tmp_path / "a.wav"))
    model = dw.load_model(str(CKPT), None).eval()
    text = "".join(s for _, s in dw.decode(x, fs, 650.0, model, device="cpu"))
    assert payload_errors(TEXT, text) <= 1, text


def test_timed_equals_decode_many():
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    mag = np.abs(rng.normal(size=(1500, 11))).astype(np.float32)
    mag[:, 5] += np.tile(np.r_[np.full(20, 4.0), np.zeros(20)], 38)[:1500]
    d = Decoder(NarrowConformer(ModelConfig()).eval(), device="cpu", stitch=StitchCfg())
    assert "".join(s for _, s in d.decode_timed(mag)) == d.decode_many([mag])[0]
