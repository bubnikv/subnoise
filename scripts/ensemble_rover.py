"""Character-level ROVER of three decoders' saved off-air predictions (no confidences needed).

    python -I scripts/ensemble_rover.py --pad pad1

Pivot run16_real; CWformer and e04 aligned to it by Levenshtein; per pivot character a weighted vote between
the three systems' aligned characters (or deletions), per gap between pivot characters a weighted vote between
the inserted strings (or nothing). Weights chosen on a calibration half of the test clips (crc32 of the clip id),
CER reported on the other half, with the single systems and the per-clip oracle on the same half.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SRC = {"pad0": ("run16_test_pad0", "test_cut_ext2", "test_cut"), "pad1": ("run16_test_pad1", "test_pad1_ext2", "test_pad1")}


def align(a: str, b: str):
    """-> (per position of a: b's char or '' ; per gap 0..len(a): b's inserted string)."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    sub, ins = [""] * n, [""] * (n + 1)
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            sub[i - 1] = b[j - 1]; i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            sub[i - 1] = ""; i -= 1
        else:
            ins[i] = b[j - 1] + ins[i]; j -= 1
    return sub, ins


def rover(p: str, others: list[str], w: tuple[float, ...]) -> str:
    al = [align(p, o) for o in others]
    out = []
    for g in range(len(p) + 1):
        votes = collections.Counter({"": w[0]})            # the pivot inserts nothing
        for (sub, ins), wi in zip(al, w[1:]):
            votes[ins[g]] += wi
        out.append(max(votes.items(), key=lambda kv: (kv[1], kv[0] == ""))[0])
        if g < len(p):
            votes = collections.Counter({p[g]: w[0]})
            for (sub, ins), wi in zip(al, w[1:]):
                votes[sub[g]] += wi
            out.append(max(votes.items(), key=lambda kv: (kv[1], kv[0] == p[g]))[0])
    return " ".join("".join(out).split())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pad", choices=SRC, default="pad1")
    a = ap.parse_args()
    from eval_offair import norm
    from subnoise.eval.score import lev
    files = SRC[a.pad]
    hyp = collections.defaultdict(dict)
    refs = {}
    for f, m in zip(files, ("run16_real", "cwformer", "e04")):
        for l in open(ROOT / "runs/offair" / f / "predictions.jsonl"):
            r = json.loads(l)
            if m in r["hyp"]:
                hyp[r["clip_id"]][m] = norm(r["hyp"][m])
                refs[r["clip_id"]] = norm(r["ref"])
    ids = [i for i in hyp if len(hyp[i]) == 3]
    cal = [i for i in ids if zlib.crc32(i.encode()) % 2 == 0]
    rep = [i for i in ids if zlib.crc32(i.encode()) % 2 == 1]

    def cer(ids_, w):
        e = n = 0
        for i in ids_:
            h = hyp[i]
            e += lev(refs[i], rover(h["run16_real"], [h["cwformer"], h["e04"]], w))
            n += len(refs[i])
        return 100 * e / n
    grid = [(1.0, b, c) for b, c in itertools.product((0.5, 0.8, 1.0, 1.2, 1.5, 2.0), (0.3, 0.5, 0.8, 1.0))]
    best = min(grid, key=lambda w: cer(cal, w))
    lines = [f"# ROVER of run16_real + CWformer + e04 ({a.pad}; weights on {len(cal)} calibration clips, "
             f"reported on {len(rep)} others)\n", f"weights (run16_real, cwformer, e04) = {best}\n",
             "| system | CER (report half) |", "|---|---|"]
    n = sum(len(refs[i]) for i in rep)
    for m in ("run16_real", "cwformer", "e04"):
        lines.append(f"| {m} | {100 * sum(lev(refs[i], hyp[i][m]) for i in rep) / n:.2f} % |")
    lines.append(f"| ROVER | **{cer(rep, best):.2f} %** |")
    lines.append(f"| oracle best of run16_real / cwformer per clip | "
                 f"{100 * sum(min(lev(refs[i], hyp[i]['run16_real']), lev(refs[i], hyp[i]['cwformer'])) for i in rep) / n:.2f} % |")
    text = "\n".join(lines)
    print(text)
    (ROOT / "runs/offair" / f"rover_{a.pad}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
