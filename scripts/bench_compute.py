"""Compute cost of every decoder on the same audio: parameters, CPU real-time factor (1 and N threads), GPU for ours.

    python -I scripts/bench_compute.py --threads 1 4 --out runs/compute/v1.md
    python -I scripts/bench_compute.py --threads 1 --models e04=onnx:ref/deepcw-engine/model_narrow.onnx cwformer=cwformer:

Audio: 60 s of the ARRL 20 WPM practice session (8 kHz, decoded as eval_offair does: our models through decode_wav's
front end and e04's stitcher, adapters through their own pipelines). Real-time factor = processing time / audio
time for one stream, i.e. CPU per channel-second for a windowed or streaming decoder (a skimmer multiplies it by its
keyed channels; IonoSpotter's e04 kernel: ~0.6 ms per keyed channel-second on AVX2 = RTF 0.0006). Thread counts are
forced for onnxruntime (intra-op) and PyTorch. Parameters: PyTorch state dicts, or ONNX initializers. --gpu adds our
PyTorch models on CUDA (only when the GPU is free: it competes with training).
"""
from __future__ import annotations

import os
import sys

THREADS = int(os.environ.get("BENCH_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import argparse
import glob
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
ARRL = "/mnt/data/subnoise/arrl-code-practice/260303_20WPM.mp3"
DEFAULT_MODELS = ["e04=onnx:ref/deepcw-engine/model_narrow.onnx", "run5a=checkpoints/run5a/best.pt",
                  "run8=checkpoints/run8/best.pt", "deepcw_std=deepcw:ref/deepcw-engine/model.onnx",
                  "deepcw_v1=deepcw:/mnt/data/subnoise/models/deepcw-v1/model.onnx:native",
                  "deepcw_app=deepcwapp:ref/deepcw-engine/model.onnx", "cwformer=cwformer:", "cwnet_v1=cwnet:",
                  "deepfist_offline=deepfist::offline", "deepfist_live=deepfist::live", "morseformer=morseformer::live"]


def audio(seconds: float = 60.0) -> np.ndarray:
    cache = ROOT / "runs/compute/arrl20_8k.npy"
    if cache.exists():
        return np.load(cache)[: int(seconds * 8000)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", ARRL, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = (np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0)[8000 * 60: 8000 * 180]
    np.save(cache, x)
    return x[: int(seconds * 8000)]


def force_ort_threads(n: int):
    import onnxruntime as ort
    orig = ort.InferenceSession

    def session(path, opt=None, providers=None, **kw):
        opt = opt or ort.SessionOptions()
        opt.intra_op_num_threads = n
        opt.inter_op_num_threads = 1
        return orig(path, opt, providers=providers or ["CPUExecutionProvider"], **kw)
    ort.InferenceSession = session


def params(spec: str) -> int | None:
    path = spec.split("=", 1)[1].split("@")[0]
    try:
        if path.endswith(".pt"):
            import torch
            ck = torch.load(path, map_location="cpu", weights_only=True)
            return int(sum(v.numel() for k, v in ck["model"].items() if not k.startswith("aux")))
        import onnx
        onnx_path = {"onnx": None}.get(path.split(":")[0], None)
        cands = [path[5:]] if path.startswith("onnx:") else []
        if path.startswith(("deepcw:", "deepcwapp:")):
            cands = [path.split(":")[1]]
        elif path.startswith("cwformer:"):
            cands = ["/mnt/data/subnoise/models/cwformer-master/web/int8.onnx"]
        elif path.startswith("cwnet:"):
            cands = ["/mnt/data/subnoise/models/cwnet-v1/deploy/cwformer_int8.onnx"]
        elif path.startswith("deepfist:"):
            cands = ["/mnt/data/subnoise/models/deepfist-exp27/deepfist.onnx"]
        elif path.startswith("morseformer:"):
            import torch
            ck = torch.load("/mnt/data/subnoise/models/morseformer/rnnt_phase11b.pt", map_location="cpu",
                            weights_only=True)
            return int(sum(v.numel() for v in ck["model"].values()))
        for c in cands:
            m = onnx.load(c)
            return int(sum(int(np.prod(t.dims)) for t in m.graph.initializer))
    except Exception:                                        # noqa: BLE001
        return None
    return None


def run_one(spec: str, x: np.ndarray, threads: int, device: str = "cpu") -> float:
    import torch
    torch.set_num_threads(threads)
    force_ort_threads(threads)
    import decode_wav as dw
    import eval_offair as eo
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    d = eo.load_models([spec])[spec.split("=", 1)[0]]
    pitch = dw.spectrum_peaks(x, 8000, 400, 1000, 1)[0][0]
    if isinstance(d, Decoder):
        d.model.to(device)
        d.device = device

        def go():
            z = stft_complex(dw.to_tile_rate(x, 8000, pitch), WIDE)
            return "".join(t for _, t in d.decode_timed(np.abs(z).astype(np.float32)))
    else:
        def go():
            return d.decode(x, 8000, pitch)
    go()                                                     # warm-up (session init, compile caches)
    t0 = time.perf_counter()
    go()
    return (time.perf_counter() - t0) / (len(x) / 8000)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--one", help=argparse.SUPPRESS)          # internal: one decoder, one thread count
    ap.add_argument("--device", default="cpu", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="runs/compute/v1.md")
    a = ap.parse_args()
    x = audio(a.seconds)
    if a.one:
        print(json.dumps({"rtf": run_one(a.one, x, THREADS, a.device)}))
        return
    rows = []
    for spec in a.models:
        name = spec.split("=", 1)[0]
        r = {"name": name, "params": params(spec)}
        runs = [(t, "cpu") for t in a.threads]
        if a.gpu and spec.split("=", 1)[1].split("@")[0].endswith((".pt",)) or (a.gpu and "onnx:" in spec):
            runs.append((1, "cuda"))
        for t, dev in runs:                                  # each in a fresh process: thread pools are global
            env = dict(os.environ, BENCH_THREADS=str(t))
            p = subprocess.run([sys.executable, "-I", __file__, "--one", spec, "--seconds", str(a.seconds),
                                "--device", dev], capture_output=True, text=True, env=env)
            line = [l for l in p.stdout.splitlines() if l.startswith("{")]
            r[f"{dev}{t if dev == 'cpu' else ''}"] = json.loads(line[-1])["rtf"] if line else None
            print(name, dev, t, r.get(f"{dev}{t if dev == 'cpu' else ''}"), (p.stderr.strip().splitlines() or [""])[-1]
                  if not line else "", flush=True)
        rows.append(r)
    cols = [f"cpu{t}" for t in a.threads] + (["cuda"] if a.gpu else [])
    lines = [f"# Compute cost ({a.seconds:g} s of ARRL 20 WPM, one stream; real-time factor = CPU time / audio time)\n",
             "IonoSpotter's e04 kernel: ~0.0006 (0.6 ms per keyed channel-second, AVX2).\n",
             "| decoder | parameters | " + " | ".join(f"RTF {c}" for c in cols) + " | ms per channel-second (1 thread) |",
             "|---|---|" + "---|" * len(cols) + "---|"]
    for r in rows:
        p = f"{r['params'] / 1e6:.2f} M" if r["params"] else "?"
        v = [f"{r[c]:.4f}" if r.get(c) is not None else "-" for c in cols]
        ms = f"{1000 * r['cpu1']:.1f}" if r.get("cpu1") is not None else "-"
        lines.append(f"| {r['name']} | {p} | " + " | ".join(v) + f" | {ms} |")
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
