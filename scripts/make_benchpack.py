"""Portable benchmark pack for the streaming kernel (engine/kernel/benchpack): speed and parity on target machines.

    python scripts/make_benchpack.py --out /path/dcws-benchpack [--minutes 8] [--real q7_m1b=checkpoints/q7_m1b/best.pt]

The pack holds the kernel source (engine/kernel/stream/dcws.c), the bench driver and run.sh, magnitude streams of
simulator scenes (our own renderer: no recorded or third-party audio, freely shareable), model blobs and the
reference outputs of this machine's AVX2 build. Models: random weights in the M1 shapes (q7_m1b's configuration at
d64 / d96 / d128; the cost does not depend on the values), shareable as they are; --real adds trained blobs, whose
weights carry their training data's terms: keep such a pack local unless the user decides otherwise.
On the target: tar xzf dcws-benchpack.tar.gz && cd dcws-benchpack && sh run.sh  (needs only a C compiler).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SHAPES = {"d64": 64, "d96": 96, "d128": 128}


def streams(n_streams: int, scenes: int, seed: int):
    """n_streams magnitude streams [T, 3] of `scenes` consecutive 12 s simulator scenes each (the 3 bins at the
    tone, as decode_wav's front end gives the kernel), and their total duration in seconds."""
    from subnoise import sim_cpp
    from subnoise.eval.decoder import WIDE
    from subnoise.features import stft_complex
    from subnoise.sim.scene import random_scene_config
    rng = np.random.default_rng(seed)
    out, secs = [], 0.0
    for s in range(n_streams):
        audio = []
        for i in range(scenes):
            cfg = random_scene_config(rng, 0.0, 12.0, 1, 800.0, (-6.0, 25.0), p_empty=0.1)
            audio.append(sim_cpp.render(cfg, seed * 100003 + s * 1009 + i, keep_audio=True)[2][0])
        x = np.concatenate(audio)
        mag = np.abs(stft_complex(x, WIDE)).astype(np.float32)
        out.append(mag[:, 4:7])                       # 800 Hz is bin 5 of the 3200 Hz tile
        secs += len(x) / 3200
    return out, secs


def random_blob(d: int, path: Path, seed: int) -> None:
    import torch
    from subnoise.config import ModelConfig
    from subnoise.export_stream import export
    from subnoise.model import NarrowConformer
    ck = torch.load(ROOT / "checkpoints/q7_m1b/best.pt", map_location="cpu", weights_only=True)
    c = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["cfg"].items()
         if k in ModelConfig.__dataclass_fields__}
    c.update(d_model=d, ff_dim=2 * d)
    torch.manual_seed(seed)
    m = NarrowConformer(ModelConfig(**c)).eval()
    export(m, str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="pack directory (a .tar.gz of it is written beside it)")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--streams", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--real", nargs="*", default=[], help="name=checkpoint.pt: trained blobs too (local use)")
    a = ap.parse_args()
    from kernel_bench_data import write_kbin
    from subnoise.export_stream import export, load_ckpt
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: choose a new directory")
    (out / "models").mkdir(parents=True)
    (out / "ref").mkdir()
    scenes = max(1, round(a.minutes * 60 / 12 / a.streams))
    mags, secs = streams(a.streams, scenes, a.seed)
    write_kbin(out / "mags.bin", mags, secs)
    for name, d in SHAPES.items():
        random_blob(d, out / "models" / f"{name}.dcws", a.seed)
    for spec in a.real:
        name, ck = spec.split("=", 1)
        export(load_ckpt(ck), str(out / "models" / f"{name}.dcws"))
    for f in ("engine/kernel/stream/dcws.c", "engine/kernel/benchpack/dcwsbench.c", "engine/kernel/benchpack/run.sh",
              "engine/kernel/benchpack/README.txt"):
        shutil.copy(ROOT / f, out)
    exe = out / "dcwsbench"
    subprocess.run(["cc", "-O3", "-march=x86-64-v3", "-ffast-math", "-o", str(exe), str(out / "dcwsbench.c"), "-lm"],
                   check=True)
    for b in sorted((out / "models").glob("*.dcws")):
        r = subprocess.run([str(exe), str(b), str(out / "mags.bin"), "--reps", "1",
                            "--write-ref", str(out / "ref" / f"{b.stem}.bin")], check=True, capture_output=True,
                           text=True)
        print(f"{b.stem}: {r.stdout.strip()}")
    exe.unlink()
    with tarfile.open(out.with_suffix(".tar.gz"), "w:gz") as t:
        t.add(out, arcname=out.name)
    print(f"{len(mags)} streams, {secs / 60:.1f} min -> {out} and {out.with_suffix('.tar.gz')}")


if __name__ == "__main__":
    main()
