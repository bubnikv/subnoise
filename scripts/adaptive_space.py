"""Timing-adaptive word spaces (Farnsworth fix in the decoder), evaluated offline on bench overs and real clips.

    python -I scripts/adaptive_space.py --models run16_real=checkpoints/run16_real/last.pt --out runs/fwspace/adapt_v1

Per over: the spliced window posteriors and key-down probabilities (the decoder's window plan), greedy CTC spans
with their frames, and for each pair of consecutive characters the inter-character gap = the longest run of
key-up frames (p_key < 0.5) between them (element gaps inside a character are shorter than letter gaps).
Rule "adaptive": when the model's own text looks Farnsworth (>= 4 words, more than half of them one letter) and
the gaps form two clusters (2-means on log gap, centres >= 1.7x apart, >= 6 gaps), a space goes where the gap is
above the clusters' geometric midpoint; otherwise the model's spaces stand. Reported: strict CER of the model's
spacing vs the adaptive spacing, per bench group (farnsworth conditions, speed control) and on real cw-morse1
test clips (padded 1 s shaped noise). Needs models with the key-state head.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from subnoise.config import BLANK_INDEX, CHARS  # noqa: E402

SPACE = CHARS.index(" ")


def posteriors(dec, mag):
    from subnoise.eval.decoder import Stitch, splice, tiles_for_over
    tiles, plan = tiles_for_over(mag, Stitch(), 3200 / 48, dec.norm, dec.repr)
    r = dec._run(tiles, with_key=True)
    return splice([x[0] for x in r], plan), splice([x[1][:, None] for x in r], plan)[:, 0]


def spans_of(lp):
    am = lp.argmax(-1)
    out, prev = [], -1
    for f, c in enumerate(am):
        c = int(c)
        if c == BLANK_INDEX:
            prev = -1
            continue
        if c == prev:
            out[-1][2] = f
            continue
        out.append([c, f, f])
        prev = c
    return out


def text_of(chars, spaces):
    s = []
    for i, c in enumerate(chars):
        if i and spaces[i - 1]:
            s.append(" ")
        s.append(CHARS[c[0]])
    return "".join(s)


def longest_up(key, a, b):
    best = cur = 0
    for v in key[a:b]:
        cur = cur + 1 if v < 0.5 else 0
        best = max(best, cur)
    return best


def respace(lp, key, single_frac=0.5, ratio_min=1.7):
    sp = spans_of(lp)
    chars = [s for s in sp if s[0] != SPACE]
    if len(chars) < 2:
        return "".join(CHARS[c[0]] for c in chars), "".join(CHARS[c[0]] for c in chars), False
    model_sp, gaps = [], []
    for i in range(len(chars) - 1):
        a, b = chars[i][2] + 1, chars[i + 1][1]
        model_sp.append(any(s[0] == SPACE and a <= s[1] < b for s in sp))
        gaps.append(longest_up(key, a, b))
    model = text_of(chars, model_sp)
    words = model.split()
    g = np.array(gaps, float)
    use = False
    if len(words) >= 4 and np.mean([len(w) == 1 for w in words]) > single_frac and (g > 0).sum() >= 6:
        lg = np.log(g[g > 0])
        lo, hi = lg.min(), lg.max()
        for _ in range(20):                                     # 2-means in log gap
            thr = (lo + hi) / 2
            if (lg <= thr).all() or (lg > thr).all():
                break
            lo, hi = lg[lg <= thr].mean(), lg[lg > thr].mean()
        if np.exp(hi - lo) >= ratio_min:
            use = True
            cut = np.exp((lo + hi) / 2)
            return model, text_of(chars, list(g > cut)), use
    return model, model, use


def two_means(g):
    """2-means on log gaps -> (low centre, high centre) in frames, or None when all gaps are one value."""
    lg = np.log(np.maximum(g, 1))
    lo, hi = lg.min(), lg.max()
    if hi - lo < 1e-9:
        return None
    for _ in range(20):
        thr = (lo + hi) / 2
        if (lg <= thr).all() or (lg > thr).all():
            break
        lo, hi = lg[lg <= thr].mean(), lg[lg > thr].mean()
    return np.exp(lo), np.exp(hi)


def respace_local(lp, key, min_run=3, ratio_min=1.7):
    """Local rule: only runs of >= min_run consecutive one-letter words (how a Farnsworth word looks when its
    letter gaps were read as word gaps). Inside a run, gaps that form two clusters (>= ratio_min apart) keep a
    space above the midpoint; otherwise the whole run is one word. Everything else keeps the model's spaces."""
    sp = spans_of(lp)
    chars = [s for s in sp if s[0] != SPACE]
    if len(chars) < 2:
        t = "".join(CHARS[c[0]] for c in chars)
        return t, t, False
    model_sp, gaps = [], []
    for i in range(len(chars) - 1):
        a, b = chars[i][2] + 1, chars[i + 1][1]
        model_sp.append(any(s[0] == SPACE and a <= s[1] < b for s in sp))
        gaps.append(longest_up(key, a, b))
    model = text_of(chars, model_sp)
    new = list(model_sp)
    # one-letter word i: spaces on both sides (or the text edge)
    single = [(i == 0 or model_sp[i - 1]) and (i == len(chars) - 1 or model_sp[i]) for i in range(len(chars))]
    used, i = False, 0
    while i < len(chars):
        if not single[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(chars) and single[j + 1]:
            j += 1
        if j - i + 1 >= min_run:                               # characters i..j, gaps i..j-1 inside the run
            g = np.array(gaps[i:j], float)
            c = two_means(g) if len(g) >= 2 else None
            if c is not None and c[1] / c[0] >= ratio_min:
                cut = np.sqrt(c[0] * c[1])
                for k in range(i, j):
                    new[k] = gaps[k] > cut
            else:
                for k in range(i, j):
                    new[k] = False
            used = True
        i = j + 1
    return model, text_of(chars, new), used


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["farnsworth", "speed"])
    ap.add_argument("--overs", type=int, default=8)
    ap.add_argument("--min-snr", type=float, default=5.0)
    ap.add_argument("--real-stride", type=int, default=10)
    ap.add_argument("--dump", action="store_true", help="print the real clips a rule changed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    import decode_wav as dw
    import eval_bench as eb
    import eval_offair as eo
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.eval.overs import snr500_amplitude
    from subnoise.eval.score import lev
    from subnoise.features import stft_complex
    decs = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        m = dw.load_model(path, None).eval()
        if not m.cfg.aux_heads:
            sys.exit(f"{name}: no key-state head")
        decs[name] = Decoder(m, device="cpu")
    tot = collections.defaultdict(collections.Counter)

    def score(group, ref, mag):
        ref = " ".join(eo.norm(ref).split())
        tot[group]["n"] += len(ref)
        for name, d in decs.items():
            lp, key = posteriors(d, mag)
            model, adapt, used = respace(lp, key)
            _, local, used_l = respace_local(lp, key)
            tot[group][name + " model"] += lev(ref, eo.norm(model))
            tot[group][name + " adaptive"] += lev(ref, eo.norm(adapt))
            tot[group][name + " used"] += used
            tot[group][name + " local"] += lev(ref, eo.norm(local))
            tot[group][name + " used_l"] += used_l
            if group.startswith("real") and (used or used_l) and a.dump:
                print(f"  [{name}] ref {ref!r}\n      model {model!r}\n      global {adapt!r}\n      local  {local!r}")
        tot[group]["overs"] += 1

    sel = [i for i, c in enumerate(eb.CONDS) if c.group in a.groups]
    jobs = [(i, s) for i in sel for s in range(max(1, round(a.overs * eb.CONDS[i].overs_scale)))]
    with mp.get_context("fork").Pool(3) as pool:
        for ci, seed, S, N, pay, ref, G in pool.imap_unordered(eb.render_job, jobs, chunksize=2):
            c = eb.CONDS[ci]
            for s in [s for s in c.snrs if s >= a.min_snr]:
                z = eb.combine((snr500_amplitude(s) * S + N).astype(np.complex64), G, "ant0")
                score(c.group if c.group != "farnsworth" else f"farnsworth {c.label}", ref,
                      np.abs(z).astype(np.float32))
    for i, r in enumerate(eo.clips("test", None, a.real_stride)):
        x, fs = eo.read_wav(r["wav_bytes"])
        x = eo.pad_noise(x, fs, 1.0, i, shaped=True)
        pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
        mag = np.abs(stft_complex(dw.to_tile_rate(x, fs, pk[0][0] if pk else 700.0), WIDE)).astype(np.float32)
        score("real air (cw-morse1 test, padded)", r["text"], mag)
    lines = [f"# Timing-adaptive word spaces ({a.out})\n",
             "strict CER: model spacing -> global rule (overs it acted on) / local rule (overs it acted on)\n",
             "| group | overs | " + " | ".join(decs) + " |", "|---|---|" + "---|" * len(decs)]
    for g in sorted(tot):
        t = tot[g]
        lines.append(f"| {g} | {t['overs']} | " + " | ".join(
            f"{100 * t[n + ' model'] / t['n']:.2f} -> {100 * t[n + ' adaptive'] / t['n']:.2f} % ({t[n + ' used']}) / "
            f"{100 * t[n + ' local'] / t['n']:.2f} % ({t[n + ' used_l']})"
            for n in decs) + " |")
    text = "\n".join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
