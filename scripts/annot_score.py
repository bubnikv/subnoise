"""Score decoders against the listening labels (scripts/annot_prepare.py + annot_page.html -> annot_labels.json).

    python -I scripts/annot_score.py /mnt/data/subnoise/derived/annot_v1 [--labels annot_labels.json] \
        [--models q7_m1b_trunc=checkpoints/q7_m1b_trunc/best.pt ...] [--blind]

The page's stored decoder texts (e04, CWformer, ours at preparation time) plus any --models, decoded from the WAV
files. Reference: the final label (--blind: the label typed before revealing the decoders). Skipped snippets are
left out; '_' (an unreadable character) matches any one character. Prosigns as letter pairs (norm_prosigns).
Reported: CER (all, sure only), call copies (call-shaped reference tokens printed exactly).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
CALL = re.compile(r"^(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,4}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?$")


def lev_wild(a: str, b: str) -> int:
    """Levenshtein distance where '_' in the reference a matches any character of b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == "_" or ca == cb else 1))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--blind", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    items = json.loads((d / "data.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    labels = json.loads(Path(a.labels or d / "annot_labels.json").read_text())["labels"]
    from eval_offair import norm_prosigns
    norm = lambda s: " ".join("".join(c for c in re.sub(r"<([A-Za-z]+)>", r"\1", (s or "").upper())  # noqa: E731
                                      if c.isalnum() or c in ",./?_ ").split())
    hyps = {it["id"]: dict(it["hyp"]) for it in items}
    if a.models:
        from annot_prepare import decode_all
        from eval_offair import load_models
        decs = load_models(a.models)
        for it in items:
            if it["id"] not in labels:
                continue
            with wave.open(str(d / it["file"])) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
            hyps[it["id"]].update(decode_all(decs, x))
    use = [it["id"] for it in items if it["id"] in labels and not labels[it["id"]].get("skip")]
    names = list(hyps[use[0]]) if use else []
    print(f"{len(use)} labelled snippets ({sum(1 for k in use if labels[k].get('unsure'))} unsure), reference: "
          f"{'blind' if a.blind else 'final'}")
    print("| decoder | CER all | CER sure only | calls copied |")
    print("|---|---|---|---|")
    for m in names:
        E = L = Es = Ls = n_call = hit = 0
        for k in use:
            ref = norm(labels[k]["blind" if a.blind else "final"])
            h = norm(norm_prosigns(hyps[k].get(m, "")))
            e = lev_wild(ref, h)
            E += e; L += len(ref)
            if not labels[k].get("unsure"):
                Es += e; Ls += len(ref)
            for t in ref.split():
                if CALL.match(t) and "_" not in t:
                    n_call += 1
                    hit += t in h.split()
        print(f"| {m} | {100 * E / max(1, L):.1f} % | {100 * Es / max(1, Ls):.1f} % | "
              f"{100 * hit / max(1, n_call):.0f} % of {n_call} |")


if __name__ == "__main__":
    main()
