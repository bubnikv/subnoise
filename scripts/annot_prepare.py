"""Snippets for listening and labelling (independent real-air references): short complete transmissions from OK1HRA's
IQ of a held-out day, with ~1 s of noise either side, as 8 kHz WAV files and a local page (no network, nothing
uploaded: OK1HRA's recordings stay local).

    python -I scripts/annot_prepare.py --iq /mnt/data/subnoise/ok1hra/iq-2026-11-28-cqww-cw --day 20261129 \
        --n 300 --out /mnt/data/subnoise/derived/annot_v1

Open <out>/index.html in a browser (file://). Protocol: listen and type blind; "reveal" then shows what three
decoders printed (e04, CWformer, ours) for fixing typos only. Labels autosave in the browser and are exported
with the page's button as annot_labels.json (the evaluation reads that file).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
FS = 8000


def snippets(cf: Path, rng, per_piece: int, chunks: int = 8, chunk_s: float = 60.0):
    from ok1hra_spots import meta, refine, render
    from ok1hra_unlabeled import spectrogram, transmissions
    mt = meta(Path(str(cf) + ".meta"))
    rate = mt["rate"]
    mm = np.memmap(cf, np.complex64, "r")
    dur = len(mm) / rate
    out = []
    for s0 in np.linspace(0, max(0.0, dur - chunk_s), chunks):
        seg = np.asarray(mm[int(s0 * rate):int((s0 + chunk_s) * rate)])
        P, nfft, hop = spectrogram(seg, rate)
        tx = [t for t in transmissions(P, nfft, hop, rate, gap_s=2) if 1.5 <= t[1] - t[0] <= 9.0
              and t[0] >= 1.0 and t[1] <= chunk_s - 1.0]
        rng.shuffle(tx)
        for t0, t1, f_off in tx[:max(1, per_piece // chunks)]:
            iq = seg[int((t0 - 1.0) * rate):int((t1 + 1.0) * rate)]
            x = render(iq, rate, refine(iq, rate, f_off, span=15.0))
            out.append(dict(piece=cf.name, t=mt["start"] + s0 + t0 - 1.0, hz=mt["center"] + f_off,
                            band=cf.name.split("-")[1], audio=x.astype(np.float32)))
    return out


def decode_all(decs, x):
    import decode_wav as dw
    from eval_offair import norm_prosigns
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    z = stft_complex(dw.to_tile_rate(x, FS, 700.0), WIDE)
    mag = np.abs(z).astype(np.float32)
    out = {}
    for name, d in decs.items():
        if isinstance(d, Decoder):
            out[name] = "".join(t for _, t in d.decode_timed(z if d.wants_complex else mag)).strip()
        else:
            out[name] = norm_prosigns(d.decode(x, FS, 700.0)) if name == "cwformer" else str(d.decode(x, FS, 700.0))
    return out


def write_wav(path: Path, x: np.ndarray):
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.7
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iq", nargs="+", required=True)
    ap.add_argument("--day", required=True, help="YYYYMMDD in the piece names (a held-out day)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--models", nargs="+", default=["e04=onnx:ref/deepcw-engine/model_narrow.onnx", "cwformer=cwformer:",
                                                     "ours=checkpoints/q7_m1b_kd256/best.pt"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists: choose a new directory")
    (out / "audio").mkdir(parents=True)
    rng = random.Random(a.seed)
    pieces = sorted(p for d in a.iq for p in Path(d).glob(f"*-{a.day}-*.cf32"))
    per = max(2, int(np.ceil(1.5 * a.n / max(1, len(pieces)))))
    cand = []
    for cf in pieces:
        try:
            cand += snippets(cf, rng, per)
        except Exception as e:        # a damaged or partial piece: skipped
            print(f"{cf.name}: {e}")
        print(f"{cf.name}: {len(cand)} candidates", flush=True)
    rng.shuffle(cand)
    cand = cand[:a.n]
    from eval_offair import load_models
    decs = load_models(a.models)
    items = []
    for i, c in enumerate(cand):
        name = f"{i:04d}.wav"
        write_wav(out / "audio" / name, c["audio"])
        items.append(dict(id=f"{c['piece']}:{c['t']:.1f}:{c['hz']:.0f}", file=f"audio/{name}", band=c["band"],
                          dur=round(len(c["audio"]) / FS, 1), hyp=decode_all(decs, c["audio"])))
        if (i + 1) % 25 == 0:
            print(f"{i + 1} decoded", flush=True)
    (out / "data.js").write_text("const ITEMS = " + json.dumps(items) + ";\n")
    (out / "index.html").write_text((ROOT / "scripts" / "annot_page.html").read_text())
    (out / "ABOUT.md").write_text(f"# Listening snippets {a.day}\n\nscripts/annot_prepare.py --day {a.day} --n {a.n}; "
                                  f"{len(items)} snippets from {len(pieces)} pieces. OK1HRA's recordings: local only, "
                                  "never committed or uploaded.\n")
    print(f"{len(items)} snippets -> {out}/index.html")


if __name__ == "__main__":
    main()
