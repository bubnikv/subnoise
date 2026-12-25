"""The eval bench's overs, decoded from audio by foreign decoders next to our models (same overs, same scoring).

    python -I scripts/eval_bench_audio.py --name cwf_bench --groups speed fading text short --overs 4 \
        --snr-step 2 --snr-max 12 --models e04=onnx:ref/deepcw-engine/model_narrow.onnx run8=checkpoints/run8/best.pt \
        cwformer=cwformer:

Each over is rendered as in scripts/eval_bench.py (signal and noise at 3200 Hz, the tone at 800 Hz, SNR in 500 Hz).
Our models (and e04 with its QDQ emulated) read the 11-bin STFT through e04's stitcher, exactly as eval_bench does;
adapters (subnoise.eval.external: cwformer, deepcw, cwnet, ...) get the mixed audio at 3200 Hz with the pitch 800 Hz
through a 450 Hz CW receiver filter around the tone at a low level (noise RMS 0.003 before the filter; CWformer
fails on open-band noise and is level-sensitive without the filter) and resample it themselves. Simulated audio is data no foreign decoder can have trained on, so this checks whether
a lead on cw-morse1 holds on unseen material. A subset of SNR points (--snr-step, --snr-max) keeps slow decoders
affordable; crossings are interpolated as in eval_bench. Writes runs/eval/<name>_<decoder>.csv in eval_bench's format.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from subnoise.eval.conditions import conditions  # noqa: E402
from subnoise.eval.decoder import WIDE, Decoder  # noqa: E402
from subnoise.eval.overs import FS, render_over, snr500_amplitude  # noqa: E402
from subnoise.eval.score import crossing, full_errors, payload_errors  # noqa: E402
from subnoise.eval.stitch import StitchCfg  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

NOISE_RMS = 0.003
# CWformer fails on noise filling the open 0-1.6 kHz band (needs a CW receiver filter: 25 WPM over, unfiltered
# 98 % CER at 0 dB, through 450 Hz 0 %); our models see only bins within ~60 Hz of the tone either way.
RX_FILTER = (575.0, 1025.0)


def load(specs):
    from subnoise.eval.external import make
    out = {}
    for s in specs:
        name, path = s.split("=", 1)
        if path.startswith("onnx:"):
            from subnoise.onnx_io import load_reference_onnx
            out[name] = Decoder(load_reference_onnx(path[5:], emulate_qdq=True), device="cpu", stitch=StitchCfg())
        elif path.endswith(".pt"):
            import torch
            from subnoise.config import ModelConfig
            from subnoise.model import NarrowConformer
            ck = torch.load(path, map_location="cpu", weights_only=True)
            m = NarrowConformer(ModelConfig(**{k: v for k, v in ck.get("cfg", {}).items()
                                               if k in ModelConfig.__dataclass_fields__}))
            m.load_state_dict(ck["model"])
            out[name] = Decoder(m.eval(), device="cpu", stitch=StitchCfg())
        else:
            out[name] = make(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["speed", "fading", "text", "short"])
    ap.add_argument("--overs", type=int, default=4)
    ap.add_argument("--snr-step", type=int, default=2)
    ap.add_argument("--snr-min", type=float, default=-12)
    ap.add_argument("--snr-max", type=float, default=12)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    decs = load(a.models)
    conds = [(i, c) for i, c in enumerate(conditions()) if c.group in a.groups and c.n_ant == 1]
    tot = {m: collections.defaultdict(lambda: [0, 0, 0]) for m in decs}
    t0 = time.time()
    for ci, c in conds:
        snrs = [s for s in c.snrs if a.snr_min <= s <= a.snr_max and (s - a.snr_min) % a.snr_step == 0]
        for seed in range(max(1, round(a.overs * c.overs_scale))):
            ov = render_over(c, seed)
            S, N = stft_complex(ov.signal, WIDE), stft_complex(ov.noise, WIDE)
            for snr in snrs:
                amp = snr500_amplitude(snr)
                z = (amp * S + N).astype(np.complex64)
                audio = None
                for m, d in decs.items():
                    if isinstance(d, Decoder):
                        hyp = d.decode_many([z if d.wants_complex else np.abs(z).astype(np.float32)],
                                            [c.fixed_bin])[0]
                    else:
                        if audio is None:
                            # receiver-like level: noise RMS 0.003 (CWformer copies best at 0.001-0.01 and degrades from 0.03);
                            # CWformer and CW-Former v1 are level-sensitive and break when overdriven
                            mix = amp * ov.signal + ov.noise
                            if RX_FILTER:                   # a CW receiver filter around the tone, as cw-morse1's
                                X = np.fft.rfft(mix, axis=-1)                  # clips have (450 Hz)
                                f = np.fft.rfftfreq(mix.shape[-1], 1 / FS)
                                X[..., (f < RX_FILTER[0]) | (f > RX_FILTER[1])] = 0
                                mix = np.fft.irfft(X, mix.shape[-1], axis=-1)
                            audio = np.clip(NOISE_RMS * mix, -1, 1).astype(np.float32)
                            audio = audio[0] if audio.ndim > 1 else audio
                        hyp = d.decode(audio, FS, 800.0)
                    t = tot[m][(ci, snr)]
                    t[0] += len(ov.payload)
                    t[1] += payload_errors(ov.payload, hyp)
                    t[2] += full_errors(ov.ref, hyp)
        print(f"  {c.group}/{c.label} done ({time.time() - t0:.0f} s)", flush=True)
    out_dir = ROOT / "runs/eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collections.defaultdict(dict)
    for m in decs:
        with open(out_dir / f"{a.name}_{m}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "condition", "decoder", "snr500_db", "payload_chars", "payload_errors", "full_errors"])
            for (ci, snr), (n, e, fe) in sorted(tot[m].items()):
                w.writerow([conditions()[ci].group, conditions()[ci].label, m, snr, n, e, fe])
        for ci, c in conds:
            pts = [(snr, e / max(1, n)) for (cj, snr), (n, e, _) in tot[m].items() if cj == ci]
            rows[(c.group, c.label)][m] = crossing(pts, 0.10)
    models = list(decs)
    lines = [f"SNR500 (dB) at payload CER 10 % ({a.overs} overs a point, SNR every {a.snr_step} dB in "
             f"[{a.snr_min:g}, {a.snr_max:g}]; nan = not reached)", "",
             "| group | condition | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    by_group = collections.defaultdict(lambda: collections.defaultdict(list))
    for (g, lab), r in rows.items():
        lines.append(f"| {g} | {lab} | " + " | ".join(f"{r[m]:.1f}" for m in models) + " |")
        for m in models:
            by_group[g][m].append(r[m])
    lines += ["", "| group mean (conditions reached by all) | " + " | ".join(models) + " |",
              "|---|" + "---|" * len(models)]
    for g, d in by_group.items():
        ok = [i for i in range(len(d[models[0]])) if all(np.isfinite(d[m][i]) for m in models)]
        lines.append(f"| {g} ({len(ok)}) | " + " | ".join(f"{np.mean([d[m][i] for i in ok]):.2f}" if ok else "-"
                                                      for m in models) + " |")
    text = "\n".join(lines)
    print(text)
    (out_dir / f"{a.name}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
