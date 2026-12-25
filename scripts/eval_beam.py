"""Greedy vs CTC prefix beam search vs beam search with the structure grammar, on real cw-morse1 clips.

    python -I scripts/eval_beam.py --ckpt checkpoints/run8/best.pt --stride 5 --out runs/beam/run8_v1

Each clip (padded with 1 s of noise shaped like its own, as eval_offair --pad-noise shaped) goes through decode_wav's
front end and ONE forward pass of the model over the whole clip (clips are short; no stitching), and its
log-probabilities are decoded greedily, by beam search, and by beam search with the character n-gram trained on the
simulator's text (subnoise.decode_beam). CER and callsigns as eval_offair.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--weights", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--length-bonus", type=float, default=0.5)
    ap.add_argument("--lm-messages", type=int, default=100_000)
    ap.add_argument("--lm-fragments", action="store_true", help="train the grammar on random pieces of messages")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import decode_wav as dw
    import eval_offair as eo
    from subnoise.decode_beam import CharNGram, beam_search, greedy
    from subnoise.eval.decoder import WIDE, TileMaker
    from subnoise.eval.score import lev
    from subnoise.features import stft_complex
    m = dw.load_model(a.ckpt, None).eval()
    lm = CharNGram.train(order=5, messages=a.lm_messages, fragments=a.lm_fragments)
    call_re = re.compile(r"^(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,4}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?$")
    variants = ["greedy", "beam"] + [f"beam+lm{w:g}" for w in a.weights]
    tot = {v: [0, 0, 0, 0] for v in variants}           # chars, errors, calls, calls copied
    os.makedirs(a.out, exist_ok=True)
    fo = open(Path(a.out) / "predictions.jsonl", "w")
    for i, r in enumerate(eo.clips(a.split, None, a.stride)):
        x, fs = eo.read_wav(r["wav_bytes"])
        x = eo.pad_noise(x, fs, 1.0, i, shaped=True)
        pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
        pitch = pk[0][0] if pk else 700.0
        mag = np.abs(stft_complex(dw.to_tile_rate(x, fs, pitch), WIDE)).astype(np.float32)
        tile = TileMaker(mag, "window", "mag")(0, mag.shape[0])
        with torch.no_grad():
            lp = m(torch.from_numpy(tile)[None, None]).float()[0].numpy()
        hyp = {"greedy": greedy(lp), "beam": beam_search(lp, beam=a.beam)}
        for w in a.weights:
            hyp[f"beam+lm{w:g}"] = beam_search(lp, beam=a.beam, lm=lm, lm_weight=w, length_bonus=a.length_bonus * w)
        ref = eo.norm(r["text"])
        calls = [t for t in ref.split() if call_re.match(t)]
        for v in variants:
            h = eo.norm(hyp[v])
            t = tot[v]
            t[0] += len(ref)
            t[1] += lev(ref, h)
            t[2] += len(calls)
            hc = collections.Counter(h.split())
            t[3] += sum(min(n, hc[c]) for c, n in collections.Counter(calls).items())
        fo.write(json.dumps({"clip_id": r["clip_id"], "snr": r["snr_250hz_db"], "ref": r["text"], "hyp": hyp}) + "\n")
        if (i + 1) % 200 == 0:
            fo.flush()
            print(f"{i + 1} clips: " + "  ".join(f"{v} {100 * tot[v][1] / tot[v][0]:.2f} %" for v in variants), flush=True)
    lines = [f"# {a.ckpt} on {a.split} (every {a.stride}th clip, padded 1 s shaped noise, one forward pass per clip)\n",
             "| decoding | CER | callsigns copied |", "|---|---|---|"]
    for v in variants:
        t = tot[v]
        lines.append(f"| {v} | {100 * t[1] / max(1, t[0]):.2f} % | {100 * t[3] / max(1, t[2]):.1f} % |")
    text = "\n".join(lines)
    print(text)
    Path(a.out, "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
