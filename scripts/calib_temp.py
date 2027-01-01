"""Temperature calibration of a model's character confidences against e04's, for IonoSpotter's extractor (its
thresholds, e.g. every character's posterior >= 0.9, were fitted on e04). runs/offair/calib_preregistered.txt.

A character's confidence is what IonoSpotter records (dcw4_stitch.c: exp of the dilated, renormalised log-probability
of its class at the span's first frame), here from our PosteriorStitcher, StitchCfg defaults (as Dan runs e04). e04:
its windowed stitch; our models: the one-pass output (cached once per clip) divided by T before the stitcher, for a
grid of T. Each emitted character is right or wrong by a Levenshtein alignment of the letters (spaces removed) with
the reference. Per model and T: the reliability table, ECE, NLL, the share of characters with p >= 0.9 and the error
rate among them (err@0.9). T_match = the smallest grid T whose err@0.9 <= e04's (fitted on --split, default
validation with train recordings excluded; --check-split applies the chosen T once).

    python -I scripts/calib_temp.py --models rc1=checkpoints/q7_m1b_rc1/best.pt --out runs/offair/calib.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ONNX = "ref/deepcw-engine/model_narrow.onnx"
GRID = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)
BINS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0000001)


def align_right(hyp: str, ref: str) -> list[bool]:
    """Per hyp character: matched to an equal reference character on a minimum-edit alignment."""
    n, m = len(hyp), len(ref)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (hyp[i - 1] != ref[j - 1]))
    ok = [False] * n
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (hyp[i - 1] != ref[j - 1]):
            ok[i - 1] = hyp[i - 1] == ref[j - 1]
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def stats(p: np.ndarray, y: np.ndarray) -> dict:
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ece = 0.0
    rows = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        k = (p >= a) & (p < b)
        if k.any():
            ece += k.mean() * abs(p[k].mean() - y[k].mean())
        rows.append((int(k.sum()), float(y[k].mean()) if k.any() else float("nan")))
    hi = p >= 0.9
    return dict(n=len(p), acc=float(y.mean()), ece=float(ece), nll=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                share9=float(hi.mean()), err9=float(1 - y[hi].mean()) if hi.any() else float("nan"), rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint.pt (stream-ready, one-pass)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--check-split", default="test", help="'' to skip")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    import decode_wav as dw
    import subnoise.eval.stitch as stitch_mod
    from eval_offair import clips, norm, pad_noise, read_wav, tune
    from subnoise.eval.decoder import FPS_OUT, WIDE, Decoder, TileMaker
    from subnoise.eval.stitch import CHARS, StitchCfg
    from subnoise.features import stft_complex
    from subnoise.streaming import stream_features, stream_forward
    torch.set_grad_enabled(False)

    stash: list = []
    orig = stitch_mod.decode_ctc_greedy

    def rec(scores, *args, **kw):               # the spans of this take with their confidences (relative frames)
        spans, am = orig(scores, *args, **kw)
        stash.clear()
        stash.extend((s.char, float(np.exp(scores[s.start_frame, CHARS.index(s.char)])))
                     for s in spans if not s.char.isspace())
        return spans, am
    stitch_mod.decode_ctc_greedy = rec

    def run_stitcher(st, feed):
        """feed: iterable of add_window args; -> committed (char, p) in order."""
        out = []
        for args in feed:
            st.add_window(*args)
            t = st.take(args[2])
            n = sum(1 for ch in t if not ch.isspace())
            out.extend(stash[:n])              # no gates, no bias: the committed spans are the take's first n
        return out

    e04 = Decoder(dw.load_model(None, ONNX).eval(), device="cpu", stitch=StitchCfg())
    ours = {k: Decoder(dw.load_model(v, None).eval(), device="cpu", stitch=StitchCfg(), stream=True)
            for k, v in (s.split("=", 1) for s in a.models)}
    step = max(1, round(3.0 * FPS_OUT))

    def collect(split, grid):
        res = {"e04": ([], [])}
        for k in ours:
            for T in grid:
                res[(k, T)] = ([], [])
        ex = split == "validation"
        for i, r in enumerate(clips(split, a.limit, 1, ex)):
            x, fs = read_wav(r["wav_bytes"])
            x = pad_noise(x, fs, 1.0, i)
            y_t = dw.to_tile_rate(x, fs, tune(x, fs, r["tone_hz"], "label"))
            mag = np.abs(stft_complex(y_t, WIDE)).astype(np.float32)
            ref = norm(r["text"]).replace(" ", "")
            # e04: the windowed stitch (Decoder.decode_timed) with the recorder on its takes
            got = []
            orig_take = stitch_mod.PosteriorStitcher.take

            def take(self, final=False):
                t = orig_take(self, final)
                n = sum(1 for ch in t if not ch.isspace())
                got.extend(stash[:n])
                return t
            stitch_mod.PosteriorStitcher.take = take
            try:
                e04.decode_timed(mag)
            finally:
                stitch_mod.PosteriorStitcher.take = orig_take
            for key, spans in [("e04", got)]:
                hyp = "".join(c for c, _ in spans)
                ok = align_right(hyp, ref)
                res[key][0].extend(p for _, p in spans)
                res[key][1].extend(ok)
            for k, d in ours.items():                  # as Decoder.decode_timed's stream branch, the output cached
                f = stream_features(mag, TileMaker(mag, "running").running, d.fps)
                lp = stream_forward(d.model, torch.from_numpy(f[None]))[0].float().numpy()
                for T in grid:
                    st = stitch_mod.PosteriorStitcher(StitchCfg())
                    z = lp / T
                    feed = [(s, z[s:min(len(z), s + step)], s + step >= len(z)) for s in range(0, len(z), step)]
                    spans = run_stitcher(st, feed)
                    hyp = "".join(c for c, _ in spans)
                    res[(k, T)][0].extend(p for _, p in spans)
                    res[(k, T)][1].extend(align_right(hyp, ref))
            if (i + 1) % 200 == 0:
                print(f"{split}: {i + 1} clips", flush=True)
        return {k: stats(np.array(p), np.array(y, float)) for k, (p, y) in res.items()}

    def table(s, title):
        head = "| | chars | acc | ECE | NLL | p>=0.9 share | err@0.9 | " + " | ".join(
            f"[{a:g},{min(b, 1):g})" for a, b in zip(BINS[:-1], BINS[1:])) + " |"
        lines = [f"### {title}", "", head, "|" + "---|" * (7 + len(BINS) - 1)]
        for k, v in s.items():
            name = k if isinstance(k, str) else f"{k[0]} T={k[1]:g}"
            cells = " | ".join(f"{n} / {acc:.3f}" if n else "-" for n, acc in v["rows"])
            lines.append(f"| {name} | {v['n']} | {v['acc']:.4f} | {v['ece']:.4f} | {v['nll']:.4f} | {v['share9']:.4f} | "
                         f"{v['err9']:.4f} | {cells} |")
        return lines

    s = collect(a.split, GRID)
    lines = [f"# Temperature calibration vs e04 (scripts/calib_temp.py), fit split {a.split}", ""]
    lines += table(s, f"{a.split}: reliability (bins: characters / accuracy)") + [""]
    chosen = {}
    for k in ours:
        e9 = s["e04"]["err9"]
        tm = next((T for T in GRID if s[(k, T)]["err9"] <= e9), None)
        tn = min(GRID, key=lambda T: s[(k, T)]["nll"])
        chosen[k] = tm
        lines.append(f"- {k}: T_match = {tm} (err@0.9 <= e04's {e9:.4f}; share p>=0.9 "
                     f"{s[(k, tm)]['share9'] if tm else float('nan'):.4f} vs e04 {s['e04']['share9']:.4f}); "
                     f"T_nll = {tn} (NLL {s[(k, tn)]['nll']:.4f})")
    if a.check_split:
        grid_c = sorted({T for T in chosen.values() if T} | {1.0})
        c = collect(a.check_split, grid_c)
        lines += ["", *table(c, f"{a.check_split} (check, the chosen T once)")]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
