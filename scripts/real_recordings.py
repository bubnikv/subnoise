"""clip_id -> recording table for a prep_real_clips.py shard directory (train.py --real-balance reads it).

    python -I scripts/real_recordings.py --data /mnt/data/subnoise/derived/cwm1_train_w12_running [--split train]

Writes <data>/clip_recording.tsv (clip_id TAB recording) from the cw-morse1 parquet of the split the shards were
made from, and prints how the shards' windows spread over recordings. Local data; not committed.
"""
from __future__ import annotations

import argparse
import collections
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from eval_offair import DATA
    rec = {}
    for f in sorted(glob.glob(str(DATA / a.split / "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=["clip_id", "recording"]):
            for r in b.to_pylist():
                rec[r["clip_id"]] = r["recording"] or "?"
    ids = np.concatenate([np.load(f)["clip_id"] for f in sorted(glob.glob(str(Path(a.data) / "*.npz")))])
    missing = sum(1 for i in ids if i not in rec)
    out = Path(a.data) / "clip_recording.tsv"
    with open(out, "w") as fh:
        for i in sorted(set(ids)):
            fh.write(f"{i}\t{rec.get(i, '?')}\n")
    c = collections.Counter(rec.get(i, "?") for i in ids)
    n = sum(c.values())
    print(f"{n} windows, {len(c)} recordings, {missing} clip ids not in the {a.split} parquet -> {out}")
    for beta in (0.0, 0.5, 1.0):
        w = {k: v ** (1 - beta) for k, v in c.items()}
        z = sum(w.values())
        top = sorted(w.items(), key=lambda kv: -kv[1])[:3]
        print(f"  balance {beta}: top recordings' shares " + ", ".join(f"{100 * v / z:.1f} %" for _, v in top)
              + f"; effective number of recordings {z * z / sum(v * v for v in w.values()):.1f}")


if __name__ == "__main__":
    main()
