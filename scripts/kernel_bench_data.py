"""Real-air inputs for the C kernel benchmark (engine/kernel/bench/kbench.c), from OK1HRA's CQ WW snippets.

    python -I scripts/kernel_bench_data.py --n 120 --out /mnt/data/subnoise/derived/kbench

For every chosen snippet (24 s of one station's channel, real contest IQ rendered to 8 kHz audio):
- tiles.bin: the exact window tiles e04's stitcher feeds the window kernel (window-normalised [T][3] features),
  recorded while e04's reference model decodes the snippet (decoder.Decoder.decode_timed, the stitcher's
  6 s windows every 3 s, shorter at the start);
- mags.bin: the 3-bin magnitude stream at the station's line (the streaming kernels normalise it themselves).
Format: "KBIN", int32 count, float32 audio seconds, then per item int32 T and T x 3 float32.
Local data (OK1HRA's recordings): local only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def write_kbin(path: Path, items: list[np.ndarray], seconds: float) -> None:
    with open(path, "wb") as f:
        f.write(b"KBIN" + struct.pack("<if", len(items), seconds))
        for a in items:
            a = np.ascontiguousarray(a, np.float32)
            f.write(struct.pack("<i", a.shape[0]) + a.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="/mnt/data/subnoise/derived/ok1hra_spots_v1")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--onnx", default=str(ROOT / "ref/deepcw-engine/model_narrow.onnx"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import decode_wav as dw
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    rows = [json.loads(l) for l in open(Path(a.data) / "index.jsonl")]
    rows = rows[::max(1, len(rows) // a.n)][:a.n]
    model = dw.load_model(None, a.onnx)
    dec = Decoder(model, device="cpu")
    tiles: list[np.ndarray] = []
    orig = dec._run

    def rec(ts, with_key=False):
        tiles.extend(np.asarray(t, np.float32).reshape(-1, 3) for t in ts)
        return orig(ts, with_key)
    dec._run = rec
    mags, secs = [], 0.0
    for i, r in enumerate(rows):
        x = np.load(Path(a.data) / f"{r['id']}.npy")
        x = x[0] if x.ndim == 2 else x
        mag = np.abs(stft_complex(dw.to_tile_rate(x, 8000, 700.0), WIDE)).astype(np.float32)   # [T, 11]
        dec.decode_timed(mag)
        p = int(np.clip(np.argmax(mag.sum(0)), 1, 9))
        mags.append(mag[:, p - 1:p + 2])
        secs += len(x) / 8000
        if (i + 1) % 20 == 0:
            print(f"{i + 1} snippets, {len(tiles)} tiles", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_kbin(out / "tiles.bin", tiles, secs)
    write_kbin(out / "mags.bin", mags, secs)
    lens = np.array([t.shape[0] for t in tiles])
    print(f"{len(rows)} snippets, {secs / 60:.1f} min audio; {len(tiles)} tiles, frames median {np.median(lens):.0f} "
          f"(min {lens.min()}, max {lens.max()}), {lens.sum() / (secs * 3200 / 48):.2f} tile frames per audio frame")
    (out / "ABOUT.md").write_text(f"# Kernel benchmark inputs\n\nscripts/kernel_bench_data.py --n {a.n}: {len(rows)} OK1HRA "
                                  f"CQ WW snippets, {secs / 60:.1f} min. Local only.\n")


if __name__ == "__main__":
    main()
