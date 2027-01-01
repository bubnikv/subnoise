"""e04 int8: which layers cost the accuracy, and do the kernel-free fixes help (runs/offair/e04int8_preregistered.txt,
round c). A proxy, not CER: every variant runs on exactly the same tiles as e04 float (one decode, all models fed the
same input), and the output distortion against float is measured: KL(float || variant) per frame, the same on frames
float reads as a character (non-blank argmax), and the argmax disagreement rate.

Variants (names as subnoise/quant.e04_variant_; all but q8 from q8m = W8A8 with input_projection and classifier
float, int8 attention products):
  q8, q8m                      references
  q8m+f:<group>                one more group float (ffn_in, ffn_out, qkv, out_proj, pw_in, pw_out; block0..2)
  q8m+asym                     asymmetric activations for the post-SiLU inputs (ffn linear2, pointwise_out)
  q8m+asymall                  asymmetric activations everywhere
  q8m+smooth<a>                SmoothQuant folded into the LayerNorms (alpha a), calibrated on validation clips of
                               recordings that also have train clips (the ones --exclude-train-recordings drops);
                               the calibration is saved (--calib-out) for eval_offair's @q8v=
  q8m+smooth<a>+asym           both

    python -I scripts/quant_scan.py --stride 6 --out runs/offair/e04int8_scan.txt
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ONNX = "ref/deepcw-engine/model_narrow.onnx"

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stride", type=int, default=6, help="every n-th evaluation clip")
    ap.add_argument("--calib", type=int, default=200, help="calibration clips (train-recording validation clips)")
    ap.add_argument("--limit", type=int, default=None, help="evaluation clips at most (smoke tests)")
    ap.add_argument("--alphas", default="0.5,0.8")
    ap.add_argument("--calib-out", default="runs/offair/e04int8_calib.pt", help="saved LayerNorm absmax")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    import decode_wav as dw
    from eval_offair import clips, pad_noise, read_wav, train_recordings, tune
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    from subnoise.quant import E04_GROUPS, E04_NORMS, e04_variant_, smooth_fold_

    torch.set_grad_enabled(False)
    f = dw.load_model(None, ONNX).eval()
    n_blocks = len(f.encoder)

    def mags(recs):
        for i, r in recs:
            x, fs = read_wav(r["wav_bytes"])
            x = pad_noise(x, fs, 1.0, i)                           # pad 1, label-tuned: as eval_offair's runs
            y = dw.to_tile_rate(x, fs, tune(x, fs, r["tone_hz"], "label"))
            yield np.abs(stft_complex(y, WIDE)).astype(np.float32)

    # calibration: per-channel max |LayerNorm output| on the train-recording validation clips (not evaluation clips)
    tr = train_recordings()
    cal = [(i, r) for i, r in enumerate(clips("validation", None)) if r["recording"] in tr][:a.calib]
    absmax, hooks = {}, []
    for b in range(n_blocks):
        for nn_ in E04_NORMS:
            name = f"encoder.{b}.{nn_}"
            mod = dict(f.named_modules())[name]

            def hook(m, inp, out, name=name):
                v = out.detach().abs().reshape(-1, out.shape[-1]).amax(0)
                absmax[name] = torch.maximum(absmax[name], v) if name in absmax else v
            hooks.append(mod.register_forward_hook(hook))
    dec = Decoder(f, device="cpu")
    for m in mags(cal):
        dec.decode_timed(m)
    for h in hooks:
        h.remove()

    torch.save({k: v.clone() for k, v in absmax.items()}, a.calib_out)     # eval_offair @q8v=...smooth reads it
    specs = ["q8", "q8m"] + [f"q8m+f:{g}" for g in E04_GROUPS] + [f"q8m+f:block{b}" for b in range(n_blocks)]
    specs += ["q8m+asym", "q8m+asymall"]
    for al in a.alphas.split(","):
        specs += [f"q8m+smooth{al}", f"q8m+smooth{al}+asym"]
    models = {}
    fold_err = 0.0
    xt = torch.randn(2, 1, 400, 3).abs()
    for al in a.alphas.split(","):                                   # the fold alone is float-exact
        m = copy.deepcopy(f)
        smooth_fold_(m, absmax, float(al))
        fold_err = max(fold_err, float((m(xt) - f(xt)).abs().max()))
    for k in specs:
        models[k] = e04_variant_(copy.deepcopy(f), k, absmax).eval()

    acc = {k: np.zeros(5) for k in models}                          # kl_sum, kl_char_sum, disagree, frames, chars

    class Tap(nn.Module):
        """Float's output to the decoder; every variant runs on the same tiles and is compared."""
        def __init__(self):
            super().__init__()
            self.f = f
            self.cfg = getattr(f, "cfg", None)
            self.stream_ready = getattr(f, "stream_ready", False)

        def forward(self, x, **kw):
            lf = self.f(x)
            pf = lf.exp()
            af = lf.argmax(-1)
            ch = af != lf.shape[-1] - 1
            for k, m in models.items():
                lq = m(x)
                kl = (pf * (lf - lq)).sum(-1)
                s = acc[k]
                s += [float(kl.sum()), float(kl[ch].sum()), float((lq.argmax(-1) != af).sum()), kl.numel(),
                      float(ch.sum())]
            return lf

    tap = Decoder(Tap(), device="cpu")
    ev = [(i, r) for i, r in enumerate(clips("validation", a.limit, a.stride, True))]
    t0 = time.time()
    for j, m in enumerate(mags(ev)):
        tap.decode_timed(m)
        if (j + 1) % 50 == 0:
            print(f"{j + 1} / {len(ev)} clips, {time.time() - t0:.0f} s", flush=True)
    ref = acc["q8m"]
    lines = [f"# e04 int8 scan (scripts/quant_scan.py): {len(ev)} validation clips (stride {a.stride}, train recordings "
             f"excluded), calibration {len(cal)} train-recording validation clips; fold check max |diff| {fold_err:.2e}",
             "", "| variant | KL / frame (1e-3) | KL / char frame (1e-3) | argmax differs % | KL vs q8m |", "|---|---|---|---|---|"]
    for k, s in acc.items():
        lines.append(f"| {k} | {1e3 * s[0] / s[3]:.3f} | {1e3 * s[1] / max(s[4], 1):.3f} | {100 * s[2] / s[3]:.3f} | "
                     f"{s[0] / ref[0]:.2f} |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
