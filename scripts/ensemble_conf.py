"""Per-clip selection between run16_real and CWformer with real confidences (and e04 as a third witness).

    python -I scripts/ensemble_conf.py --stride 4 --out runs/ensemble/conf_v1

Every --stride-th cw-morse1 test clip, padded 1 s of shaped noise (eval_offair's padding): run16_real's spliced
window posteriors (greedy text, per character the max posterior at its emission), CWformer (text, per token its
softmax probability), e04 through the window kernel (text). Features: each system's mean / minimum confidence,
share of characters under 0.6, length, and the pairwise agreements. A logistic selector (run16_real vs CWformer)
fit on the calibration half (crc32 of the clip id), CER reported on the other half against both singles, the
text-only selector and the per-clip oracle.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="checkpoints/run16_real/last.pt", help="our system R")
    ap.add_argument("--kernel", action="store_true", help="run R through the C kernels (KernelDecoder)")
    ap.add_argument("--reuse", default=None,
                    help="rows.jsonl of an earlier run with the same --stride: CWformer and e04 copied, not rerun")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    import decode_wav as dw
    import eval_offair as eo
    from adaptive_space import posteriors, spans_of
    from subnoise.config import CHARS
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.eval.external import CWformerWeb
    from subnoise.eval.kernel_decoder import KernelDecoder
    from subnoise.eval.score import lev
    from subnoise.features import stft_complex
    os.makedirs(a.out, exist_ok=True)
    path = Path(a.out) / "rows.jsonl"
    done = {json.loads(l)["clip_id"] for l in open(path)} if path.exists() else set()
    m = dw.load_model(a.ckpt, None).eval()
    R = KernelDecoder(m) if a.kernel else Decoder(m, device="cpu")
    old = {}
    if a.reuse:
        old = {o["clip_id"]: o for o in map(json.loads, open(a.reuse))}
    C = None if a.reuse else CWformerWeb(threads=1)
    E = None if a.reuse else KernelDecoder(blob="/mnt/data/subnoise/derived/kbench/e04.fused")
    with open(path, "a") as fo:
        for i, r in enumerate(eo.clips("test", None, a.stride)):
            if r["clip_id"] in done or (a.reuse and r["clip_id"] not in old):
                continue
            x, fs = eo.read_wav(r["wav_bytes"])
            x = eo.pad_noise(x, fs, 1.0, i, shaped=True)
            pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
            pitch = pk[0][0] if pk else 700.0
            mag = np.abs(stft_complex(dw.to_tile_rate(x, fs, pitch), WIDE)).astype(np.float32)
            lp, _ = posteriors(R, mag)
            sp = spans_of(lp)
            rtext = " ".join("".join(CHARS[s[0]] for s in sp).split())
            rconf = [float(np.exp(lp[s[1]:s[2] + 1, s[0]].max())) for s in sp if CHARS[s[0]] != " "]
            if a.reuse:
                o = old[r["clip_id"]]
                ctext, cc, etext = o["C"], o["Cc"], o["E"]
            else:
                ctext, cconf = C.decode_conf(x, fs, pitch)
                cc = [c for c, t in zip(cconf, ctext) if t.strip()]
                etext = "".join(t for _, t in E.decode_timed(mag))
            fo.write(json.dumps({"clip_id": r["clip_id"], "ref": r["text"], "R": rtext, "Rc": rconf, "C": ctext,
                                 "Cc": cc, "E": etext}) + "\n")
            if (i + 1) % 100 == 0:
                fo.flush()
                print(f"{i + 1} clips", flush=True)
    rows = [json.loads(l) for l in open(path)]
    norm = eo.norm

    def stats(c):
        c = np.array(c) if c else np.array([0.0])
        return [c.mean(), c.min(), (c < 0.6).mean()]
    X, err = [], []
    for r in rows:
        ref, Rt, Ct, Et = norm(r["ref"]), norm(r["R"]), norm(r["C"]), norm(r["E"])
        L = max(1, len(Rt), len(Ct))
        X.append(stats(r["Rc"]) + stats(r["Cc"]) + [lev(Rt, Ct) / L, lev(Rt, Et) / L, lev(Ct, Et) / L,
                                                    (len(Rt) - len(Ct)) / L, 1.0])
        err.append((lev(ref, Rt), lev(ref, Ct), len(ref)))
    X, err = np.array(X), np.array(err, float)
    cal = np.array([zlib.crc32(r["clip_id"].encode()) % 2 == 0 for r in rows])
    y = np.where(err[:, 1] < err[:, 0], 1.0, np.where(err[:, 0] < err[:, 1], 0.0, 0.5))

    def fit(cols):
        Xc = X[:, cols]
        mu, sd = Xc[cal].mean(0), Xc[cal].std(0) + 1e-9
        Z = (Xc - mu) / sd
        Z[:, -1] = 1.0
        w = np.zeros(Z.shape[1])
        for _ in range(4000):
            p = 1 / (1 + np.exp(-Z[cal] @ w))
            w -= 0.3 * Z[cal].T @ (p - y[cal]) / cal.sum()
        p = 1 / (1 + np.exp(-Z[~cal] @ w))
        e = np.where(p > 0.5, err[~cal, 1], err[~cal, 0])
        return 100 * e.sum() / err[~cal, 2].sum()
    n = err[~cal, 2].sum()
    lines = [f"# Ensemble with confidences ({len(rows)} padded test clips; report half {int((~cal).sum())})\n",
             "| system | CER |", "|---|---|",
             f"| {Path(a.ckpt).parent.name} | {100 * err[~cal, 0].sum() / n:.2f} % |", f"| CWformer | {100 * err[~cal, 1].sum() / n:.2f} % |",
             f"| selector, text agreement only | {fit([6, 7, 8, 9, 10]):.2f} % |",
             f"| selector, confidences + agreement | **{fit(list(range(11))):.2f} %** |",
             f"| oracle per clip | {100 * err[~cal, :2].min(1).sum() / n:.2f} % |"]
    text = "\n".join(lines)
    print(text)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
