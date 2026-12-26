"""Tier-2 labels for the harvested OK1HRA windows: consensus text fragments (M3 groundwork).

    python -I scripts/ok1hra_consensus.py --src /mnt/data/subnoise/derived/ok1hra_calls_w \
        --out /mnt/data/subnoise/derived/ok1hra_cons_w

Tier 1 labels each 12 s window with the confirmed call only. Here two of our decoders of different shape and data
(q7_m1a: d64 windowed; run16_real: d128) decode the window, and IonoSpotter's tap text of the same over (e04 live,
on the receiver itself) is the third witness. A window is labelled when both decoders give the same words, at
least --min-words interior words (the first and last word may be cut by the window edges, so they are dropped)
remain, every interior word is in the tap text, and the harvested call is among the decoded words. The label is
the interior text, kind 1: partial CTC with wildcards on both sides (subnoise.partial_ctc), so text outside the
fragment is neither required nor suppressed. Shards as the harvest's (subset of its windows, new targets).
Local data (OK1HRA's recordings): local training only, never committed or redistributed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--a", default="checkpoints/q7_m1a/best.pt")
    ap.add_argument("--b", default="checkpoints/run16_real/last.pt")
    ap.add_argument("--min-words", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="windows per shard (0: all; for a quick look)")
    ap.add_argument("--labels-from", default=None,
                    help="no decoding: copy the labels of an earlier run (its --out) onto the same windows of --src "
                         "by clip id (e.g. the harvest's running-norm shards, which window-norm decoders cannot read)")
    a = ap.parse_args()
    if a.labels_from:
        return copy_labels(a)
    import torch
    torch.set_num_threads(2)
    import decode_wav as dw
    from eval_offair import norm
    from subnoise.config import CHAR_TO_INDEX, CHARS
    from subnoise.eval.decoder import Decoder
    from subnoise.eval.stitch import decode_ctc_greedy, dilated_log_probs, lane_text
    decs = [Decoder(dw.load_model(p, None).eval(), device="cpu", batch=64) for p in (a.a, a.b)]
    for d in decs:
        if d.norm != "window":
            raise ValueError("the harvest's window shards need window-normalised models")

    def text(lp):
        spans, _ = decode_ctc_greedy(dilated_log_probs(lp), 67, "none", 0)
        return norm(lane_text(spans, False)[0])
    os.makedirs(a.out, exist_ok=True)
    st = collections.Counter()
    lens = []
    for shard in sorted(Path(a.src).glob("*.npz")):
        z = np.load(shard, allow_pickle=False)
        feats, cid = z["feats"], z["clip_id"]          # read once (each z[...] rereads the whole member)
        meta = [json.loads(l) for l in open(shard.with_suffix(".jsonl"))]
        n = len(meta) if not a.limit else min(a.limit, len(meta))
        tiles = [feats[i].astype(np.float32) for i in range(n)]
        hyp = [[text(lp) for lp in d._run(tiles)] for d in decs]
        keep, tg, off, ids, rows = [], [], [0], [], []
        for i in range(n):
            st["windows"] += 1
            wa, wb = hyp[0][i].split(), hyp[1][i].split()
            if wa != wb:
                continue
            st["decoders agree"] += 1
            inner = wa[1:-1]
            if len(inner) < a.min_words:
                continue
            st[f">= {a.min_words} interior words"] += 1
            tap = set(norm(meta[i]["tap_text"]).split())
            if not all(w in tap for w in inner):
                continue
            st["IonoSpotter agrees"] += 1
            if meta[i]["call"] not in wa:
                continue
            st["call among the words"] += 1
            frag = " ".join(inner)
            keep.append(i)
            tg.extend(CHAR_TO_INDEX[c] for c in frag)
            off.append(len(tg))
            ids.append(str(cid[i]))
            rows.append({**meta[i], "label": frag})
            lens.append(len(frag))
        if keep:
            k = np.array(keep)
            np.savez(Path(a.out) / shard.name, feats=feats[k], key=z["key"][k], key_mask=z["key_mask"][k],
                     has_key=z["has_key"][k], targets=np.array(tg, np.int8), offsets=np.array(off, np.int64),
                     snr=z["snr"][k], clip_id=np.array(ids), norm=z["norm"], kind=np.ones(len(k), np.int8))
            with open(Path(a.out) / shard.with_suffix(".jsonl").name, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        print(f"{shard.name}: {n} windows, {len(keep)} labelled", flush=True)
    funnel = "\n".join(f"- {k}: {v} ({100 * v / max(1, st['windows']):.0f} %)" for k, v in st.items())
    about = (f"# OK1HRA consensus fragments (tier 2)\n\nscripts/ok1hra_consensus.py --src {a.src} (decoders {a.a}, "
             f"{a.b}; interior words >= {a.min_words}, all in IonoSpotter's tap text, call among them): "
             f"{len(lens)} windows, fragment length median {int(np.median(lens)) if lens else 0} characters, "
             f"kind 1 (partial CTC). OK1HRA's recordings: local only.\n\n{funnel}\n")
    print(about)
    (Path(a.out) / "ABOUT.md").write_text(about)
    assert CHARS[CHAR_TO_INDEX[" "]] == " "


def copy_labels(a):
    from subnoise.config import CHAR_TO_INDEX
    os.makedirs(a.out, exist_ok=True)
    total = 0
    for lab in sorted(Path(a.labels_from).glob("*.jsonl")):
        rows = [json.loads(l) for l in open(lab)]
        shard = Path(a.src) / lab.with_suffix(".npz").name
        z = np.load(shard, allow_pickle=False)
        cid = [str(c) for c in z["clip_id"]]
        where = {c: i for i, c in enumerate(cid)}
        lz = np.load(lab.with_suffix(".npz"), allow_pickle=False)
        want = [str(c) for c in lz["clip_id"]]
        if len(want) != len(rows) or any(c not in where for c in want):
            raise ValueError(f"{shard.name}: the labelled windows are not all in --src")
        k = np.array([where[c] for c in want])
        tg, off = [], [0]
        for r in rows:
            tg.extend(CHAR_TO_INDEX[ch] for ch in r["label"])
            off.append(len(tg))
        if not np.array_equal(np.array(tg, np.int8), lz["targets"]):
            raise ValueError(f"{lab.name}: labels and targets disagree")
        np.savez(Path(a.out) / shard.name, feats=z["feats"][k], key=z["key"][k], key_mask=z["key_mask"][k],
                 has_key=z["has_key"][k], targets=lz["targets"], offsets=lz["offsets"], snr=z["snr"][k],
                 clip_id=np.array(want), norm=z["norm"], kind=np.ones(len(k), np.int8))
        (Path(a.out) / lab.name).write_text(lab.read_text())
        total += len(k)
        print(f"{shard.name}: {len(k)} windows", flush=True)
    about = (f"# OK1HRA consensus fragments (tier 2), {a.src}\n\nThe labels of {a.labels_from} (see its ABOUT.md) on "
             f"the same windows of {a.src} (scripts/ok1hra_consensus.py --labels-from): {total} windows, kind 1. "
             f"OK1HRA's recordings: local only.\n")
    (Path(a.out) / "ABOUT.md").write_text(about)
    print(about)


if __name__ == "__main__":
    main()
