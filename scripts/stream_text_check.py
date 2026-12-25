"""Stream-native text decoding (subnoise.stream_text, the reference for libdcwt) vs the evaluation's one-pass
stitcher decoding on real clips: text agreement and CER of both, per setting.

    python -I scripts/stream_text_check.py --ckpt checkpoints/q7_m1b/best.pt --stride 20 [--out FILE.npz]

--out saves the model outputs (log-probs, key logits) for the C tests.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SETTINGS = {"plain": {}, "wgate": dict(word_gate=0.5, word_gate_ctx_s=3.0),
            "silence+wgate": dict(gap_rule="silence", word_gate=0.5, word_gate_ctx_s=3.0),
            "strict (tests)": dict(gap_rule="silence", silence_s=0.25, word_gate=0.97, word_gate_ctx_s=0.5),
            "short gaps (tests)": dict(word_gap_s=0.3, word_gate=0.97)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import decode_wav as dw
    import eval_offair as eo
    from subnoise.eval.decoder import WIDE, TileMaker
    from subnoise.eval.score import lev
    from subnoise.eval.stitch import PosteriorStitcher, StitchCfg
    from subnoise.features import stft_complex
    from subnoise.stream_text import decode
    from subnoise.streaming import stream_features, stream_forward
    m = dw.load_model(a.ckpt, None).eval()
    err = {k: [0, 0, 0] for k in SETTINGS}     # stitcher errors, stream-text errors, differing clips
    n_ref, saved = 0, {}
    for i, r in enumerate(eo.clips("test", None, a.stride)):
        x, fs = eo.read_wav(r["wav_bytes"])
        if a.pad > 0:
            x = eo.pad_noise(x, fs, a.pad, i, shaped=True)
        pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
        pitch = pk[0][0] if pk else 700.0
        mag = np.abs(stft_complex(dw.to_tile_rate(x, fs, pitch), WIDE)).astype(np.float32)
        f = stream_features(mag, TileMaker(mag, "running").running, 3200 / 48)
        with torch.no_grad():
            lp, kl = stream_forward(m, torch.from_numpy(f[None]), return_aux=True)
        lp, kl = lp[0].float().numpy(), kl[0].float().numpy()
        if a.out and len(saved) < 400:
            saved[f"lp{len(saved) // 2}"] = lp
            saved[f"kl{len(saved) // 2}"] = kl
        ref = eo.norm(r["text"])
        n_ref += len(ref)
        for k, kw in SETTINGS.items():
            st = PosteriorStitcher(StitchCfg(**kw))
            st.add_window(0, lp, True, 1 / (1 + np.exp(-kl)))
            st.take(True)
            t1 = eo.norm(st.transcript)
            t2 = eo.norm(decode(lp, kl, chunk=7, **kw))
            err[k][0] += lev(ref, t1)
            err[k][1] += lev(ref, t2)
            if t1 != t2:
                err[k][2] += 1
                if err[k][2] <= 3:
                    print(f"[{k}] stitch: {t1!r}\n[{k}] stream: {t2!r}")
    n = i + 1
    for k, (e1, e2, d) in err.items():
        print(f"{k}: {n} clips, CER stitcher {100 * e1 / n_ref:.2f} %, stream text {100 * e2 / n_ref:.2f} %, "
              f"texts differ {d}")
    if a.out:
        np.savez_compressed(a.out, **saved)


if __name__ == "__main__":
    main()
