"""Re-decode saved posteriors (skimmer_replay --save-post: posts.npz, `<model>__<k>` log-probs, `__key` key-down
logits) through libdcwt, greedy and with the grammar beam (docs/GRAMMAR_BEAM.md), into replay-shaped directories the
existing scorers read (synth_band score, dict_policy, weak_score ...): <out>/<slice>/decodes.jsonl with one hypothesis
per arm, summary.md copied.

    python -I scripts/grammar_redecode.py --src runs/synth/postk --out runs/synth/gram --model rc1 \
        --arm G0= --arm BG=/mnt/data/subnoise/derived/grammar/bg_lw1.txt --arm BGM=...:mem

An arm: NAME=GRAMMAR[:mem] (empty GRAMMAR: the greedy decoder; :mem a per-track call memory, tracks = 50 Hz buckets,
transmissions in time order, each read's call-shaped tokens added after it). Decode settings: see --decode. The replays so far ran the DEFAULT decode (blank rule 2.01 s, no gate, no bias) for every model: that
is --decode default (the stored hypotheses); --decode release for the release decode (models with a key head).
--check: G0 must reproduce the stored hypotheses.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

RELEASE = dict(gap_rule="silence", silence_s=0.7, word_gate=0.5, word_gate_ctx_s=3.0, space_bias=-0.5, blank_bias=-1.0)
DEFAULT = dict(gap_rule="blank", word_gap_s=2.01)     # StitchCfg's defaults: what the replays ran ("@kernel,onepass")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="directory of slices with posts.npz + decodes.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=GRAMMAR[:mem]")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--delay", type=float, default=2.0, help="the beam's delay bound, s")
    ap.add_argument("--slices", default="", help="comma-separated slice names (default: all)")
    ap.add_argument("--check", action="store_true", help="G0 (greedy) must equal the stored hypothesis")
    ap.add_argument("--decode", choices=("default", "release"), default="default")
    a = ap.parse_args()
    from eval_falsetext import CALL_RE
    from eval_offair import norm
    from subnoise.stream_text import CallMemory, CStreamText, Grammar
    arms = []
    grammars = {}
    for spec in a.arm:
        name, rest = spec.split("=", 1)
        path, _, flag = rest.partition(":mem")
        mem = rest.endswith(":mem")
        path = rest[:-4] if mem else rest
        if path and path not in grammars:
            grammars[path] = Grammar(path)
        arms.append((name, grammars.get(path), mem))
    want = set(filter(None, a.slices.split(",")))
    src = Path(a.src)
    dirs = sorted(d for d in src.iterdir() if (d / "posts.npz").exists() and (not want or d.name in want))
    out = Path(a.out)
    mismatch = total = 0
    for d in dirs:
        z = np.load(d / "posts.npz")
        recs = [json.loads(l) for l in open(d / "decodes.jsonl")]
        cfg = RELEASE if a.decode == "release" and not a.model.startswith("e04") else DEFAULT
        order = sorted(range(len(recs)), key=lambda k: recs[k]["t0"])
        mems = {name: {} for name, _, mem in arms if mem}
        hyps = [dict() for _ in recs]
        for k in order:
            key = f"{a.model}__{k}"
            if key not in z:
                continue
            lp = z[key].astype(np.float32)
            kl = z[f"{key}__key"].astype(np.float32) if f"{key}__key" in z else np.zeros(len(lp), np.float32)
            if cfg is RELEASE and f"{key}__key" not in z:
                raise SystemExit(f"{d}/{key}: no key-down logits (re-run skimmer_replay --save-post with keys)")
            track = round(recs[k]["khz"] * 20)          # 50 Hz buckets
            for name, g, mem in arms:
                m = None
                if mem:
                    m = mems[name].get(track) or mems[name].setdefault(track, CallMemory(64))
                if g is None and not mem:
                    st = CStreamText(**cfg)
                else:
                    st = CStreamText(beam=a.beam, beam_delay_s=a.delay, grammar=g, memory=m, **cfg)
                t = st.push(lp, kl) + st.flush()
                hyps[k][name] = t
                if m is not None:
                    for tok in norm(t).split():
                        if CALL_RE.match(tok):
                            m.add(tok)
            if a.check:
                total += 1
                g0 = next((hyps[k][n] for n, g, mem in arms if g is None and not mem), None)
                if g0 is not None and g0 != recs[k]["hyp"].get(a.model):
                    mismatch += 1
        od = out / d.name
        od.mkdir(parents=True, exist_ok=True)
        if (d / "summary.md").exists():
            shutil.copy(d / "summary.md", od / "summary.md")
        tmp = od / "decodes.jsonl.tmp"
        with open(tmp, "w") as f:
            for r, h in zip(recs, hyps):
                r2 = dict(r)
                r2["hyp"] = {f"{a.model}_{n}" if n else a.model: t for n, t in h.items()}
                f.write(json.dumps(r2) + "\n")
        tmp.replace(od / "decodes.jsonl")
        print(f"{d.name}: {len(recs)} transmissions", flush=True)
    if a.check:
        print(f"check: G0 differs from the stored hypothesis in {mismatch} of {total} transmissions")


if __name__ == "__main__":
    main()
