"""Re-score finished eval_offair runs with the front end tuned to the labelled station (eval_offair --tune label).

    python -I scripts/offair_retune.py runs/offair/q7_q7_m1b_test_pad1 [more run dirs ...]

eval_offair centres the front end on the clip's strongest peak; in 2.8 % of the cw-morse1 test clips that peak is
more than 40 Hz from the labelled tone, i.e. another station, and the decoders copy that one (~100 % CER there,
~40 % of all padded errors). This re-decodes only those clips, tuned to the label, with the run's own models,
padding and seeds (every other clip is unchanged), and writes <run>_label/ (predictions.jsonl, run_config.json with
tune = label, summary.md) as `eval_offair --tune label` would.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pad", type=float, default=None, help="runs without run_config.json (before 25 Dec): their --pad")
    ap.add_argument("--models", nargs="+", default=None,
                    help="runs without run_config.json: name=spec of the models to re-decode (others are dropped)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import decode_wav as dw
    from eval_offair import clips, load_models, pad_noise, read_wav, summary, tune
    from subnoise.eval.decoder import WIDE, Decoder, over_mag
    from subnoise.features import stft_complex
    for run in map(Path, a.runs):
        if (run / "run_config.json").exists():
            conf = json.loads((run / "run_config.json").read_text())
        elif a.pad is not None and a.models:            # the defaults of eval_offair then
            conf = {"split": "test", "pad": a.pad, "pad_noise": "white", "models": a.models, "limit": None, "stride": 1}
        else:
            sys.exit(f"{run}: no run_config.json; give --pad and --models")
        keep = [m.split("=", 1)[0] for m in conf["models"]]
        if conf.get("tune", "peak") != "peak":
            print(f"{run}: already tuned to the label")
            continue
        rows = {json.loads(l)["clip_id"]: json.loads(l) for l in open(run / "predictions.jsonl")}
        decs = load_models(conf["models"])
        out = run.with_name(run.name + "_label")
        out.mkdir(exist_ok=True)
        n_re = 0
        with open(out / "predictions.jsonl", "w") as fo:
            for i, r in enumerate(clips(conf["split"], conf["limit"], conf["stride"],
                                        conf.get("exclude_train_recordings", False))):
                row = rows.get(r["clip_id"])
                if row is None:
                    continue
                row["hyp"] = {k: v for k, v in row["hyp"].items() if k in keep}
                x, fs = read_wav(r["wav_bytes"])
                x = pad_noise(x, fs, conf["pad"], i, shaped=conf.get("pad_noise", "white") == "shaped")
                pitch, peak = tune(x, fs, r["tone_hz"], "label"), tune(x, fs, r["tone_hz"], "peak")
                if pitch != peak:
                    y_t = dw.to_tile_rate(x, fs, pitch)
                    z = stft_complex(y_t, WIDE)
                    mag = np.abs(z).astype(np.float32)
                    for name, d in decs.items():
                        if isinstance(d, Decoder):
                            row["hyp"][name] = "".join(t for _, t in d.decode_timed(z if d.wants_complex else (over_mag(y_t, d.short_win) if getattr(d, "short_win", 0) else mag)))
                        else:
                            row["hyp"][name] = d.decode(x, fs, pitch)
                    row["pitch"] = round(pitch, 1)
                    n_re += 1
                fo.write(json.dumps(row) + "\n")
        (out / "run_config.json").write_text(json.dumps(dict(conf, tune="label"), indent=1) + "\n")
        print(f"{run}: {n_re} clips re-decoded at the labelled tone -> {out}")
        summary(out / "predictions.jsonl", out / "summary.md")


if __name__ == "__main__":
    main()
