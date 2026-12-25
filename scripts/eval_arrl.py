"""ARRL W1AW code-practice sessions (5-40 WPM; Farnsworth below 18 WPM) decoded by every model, CER per session.

    python -I scripts/eval_arrl.py --out runs/arrl/v1 --models e04=onnx:ref/deepcw-engine/model_narrow.onnx cwformer=cwformer:

Audio: /mnt/data/subnoise/arrl-code-practice/*WPM.mp3 (ffmpeg to 8 kHz mono, cached under runs/arrl/wav). Reference:
ARRL's transcript, cleaned as DeepFist's eval_real_session (uppercase letters and digits only); CER space-normalised
(spaces removed on both sides). Clean computer-sent audio: it tests speed range and Farnsworth, not weak signals.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SRC = Path("/mnt/data/subnoise/arrl-code-practice")


def sessions():
    out = []
    for mp3 in sorted(SRC.glob("*WPM.mp3")):
        base = mp3.name.replace("WPM.mp3", "")                       # 260303_20, 260304_075
        day, spd = base.split("_")
        txt = SRC / f"{day}_{'07_5' if spd == '075' else spd}.txt"
        if txt.exists():
            out.append((base, mp3, txt, 7.5 if spd == "075" else float(spd)))
    return out


def wav8k(mp3: Path) -> np.ndarray:
    cache = ROOT / "runs/arrl/wav" / (mp3.stem + ".npy")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                             capture_output=True, check=True).stdout
        np.save(cache, np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0)
    return np.load(cache)


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]+", " ", t.upper())).replace(" ", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/arrl/v1")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import decode_wav as dw
    import eval_offair as eo
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.eval.score import lev
    from subnoise.features import stft_complex
    decs = eo.load_models(a.models)
    os.makedirs(a.out, exist_ok=True)
    rows, tot = [], {m: [0, 0] for m in decs}
    for base, mp3, txt, wpm in sessions():
        x = wav8k(mp3)
        ref = clean(txt.read_text(encoding="utf-8", errors="ignore"))
        pitch = dw.spectrum_peaks(x[: 8000 * 120], 8000, 400, 1000, 1)[0][0]
        mag = None
        r = {"session": base, "wpm": wpm, "ref_chars": len(ref), "cer": {}}
        for m, d in decs.items():
            if isinstance(d, Decoder):
                if mag is None:
                    mag = np.abs(stft_complex(dw.to_tile_rate(x, 8000, pitch), WIDE)).astype(np.float32)
                h = "".join(t for _, t in d.decode_timed(mag))
            else:
                h = d.decode(x, 8000, pitch)
            e = lev(ref, clean(h))
            tot[m][0] += e
            tot[m][1] += len(ref)
            r["cer"][m] = e / max(1, len(ref))
        rows.append(r)
        print(base, " ".join(f"{m} {100 * c:.1f} %" for m, c in r["cer"].items()), flush=True)
    Path(a.out, "results.json").write_text(json.dumps(rows, indent=1))
    models = list(decs)
    lines = ["# ARRL code practice, CER per session (space-normalised)\n",
             "| session | WPM | chars | " + " | ".join(models) + " |", "|---|---|---|" + "---|" * len(models)]
    for r in sorted(rows, key=lambda r: r["wpm"]):
        lines.append(f"| {r['session']} | {r['wpm']:g} | {r['ref_chars']} | " +
                     " | ".join(f"{100 * r['cer'][m]:.1f} %" for m in models) + " |")
    lines.append("| **all** | | | " + " | ".join(f"**{100 * tot[m][0] / max(1, tot[m][1]):.1f} %**" for m in models) + " |")
    slow = [r for r in rows if r["wpm"] < 18]
    if slow:
        lines.append("| Farnsworth (< 18 WPM) | | | " + " | ".join(
            f"{100 * sum(r['cer'][m] * r['ref_chars'] for r in slow) / sum(r['ref_chars'] for r in slow):.1f} %"
            for m in models) + " |")
    text = "\n".join(lines)
    print(text)
    Path(a.out, "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
