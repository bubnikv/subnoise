"""Edge characters scored against the agreed truncation rule (docs/STATUS.md, 27 Dec): synthetic Morse with exact
element timing (edge_tests/cutchar.py), the audio starting (ending) L dits of silence before the first (after the
last) mark, L swept; plus truncated characters (the audio starting inside the first character).

    python -I scripts/edge_tests/rule_test.py 60 out.jsonl e04=onnx:ref/deepcw-engine/model_narrow.onnx \
        q7_m1b_trunc=checkpoints/q7_m1b_trunc/best.pt ...

Expected by the rule: L < 2 dits -> the edge character not decoded and the word flagged truncated; 2 <= L < 5 ->
decoded, flagged; L >= 5 -> decoded, not flagged; a character cut inside -> not decoded, flagged. Reported per
decoder and L: % with the edge character decoded (the edge word intact), and for models with the word-completeness
head the mean probability that the edge word is truncated (first word's frames for the start, last word's for the
end; one pass over the clip).
"""
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutchar import FS, F0, MORSE, WORDS, call, classify, decode, keying, load_models, render  # noqa: E402

LEADS = [0.0, 0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0, 15.0]     # dits
EXPECT = lambda L: ("dropped", "trunc") if L < 2 else ("intact", "trunc") if L < 5 else ("intact", "complete")  # noqa


def head_probs(model, x):
    """(p first word truncated, p last word truncated) from one pass of a model with the word-completeness head."""
    import torch
    import decode_wav as dw
    from subnoise.eval.decoder import WIDE, TileMaker
    from subnoise.features import stft_complex
    cfg = model.cfg
    mag = np.abs(stft_complex(dw.to_tile_rate(x, FS, F0), WIDE)).astype(np.float32)
    tile = TileMaker(mag, cfg.input_norm, "mag")(0, mag.shape[0])
    f = torch.from_numpy(np.ascontiguousarray(tile, np.float32))
    f = f[None] if f.ndim == 3 else f[None, None]
    with torch.no_grad():
        lp, _, _, tr = model(f, return_aux=True, return_trunc=True)
    top = lp[0].argmax(-1).numpy()
    from subnoise.config import BLANK_INDEX, CHARS
    sp = CHARS.index(" ")
    chars = np.nonzero((top != BLANK_INDEX) & (top != sp))[0]
    if len(chars) == 0:
        return np.nan, np.nan
    p = torch.sigmoid(tr[0]).numpy()
    # the first word's frames: up to the first space after the first character; the last word's: from the last space
    spaces = np.nonzero(top == sp)[0]
    a_end = next((s for s in spaces if s > chars[0]), chars[-1])
    b_start = next((s for s in spaces[::-1] if s < chars[-1]), chars[0])
    return float(p[:a_end + 1, 0].mean()), float(p[b_start:, 1].mean())


def main():
    n_tx, out = int(sys.argv[1]), sys.argv[2]
    decs = load_models(sys.argv[3:])
    heads = {n: d.model for n, d in decs.items() if hasattr(d, "model") and getattr(d.model.cfg, "trunc_head", False)}
    rng, nrng = random.Random(11), np.random.default_rng(11)
    res = collections.defaultdict(list)
    with open(out, "w") as fo:
        for i in range(n_tx):
            wpm, snr = rng.choice([15, 20, 25, 32]), rng.choice([20.0, 6.0])
            dit = 1.2 / wpm
            words = [call(rng) if rng.random() < 0.5 else rng.choice(WORDS) for _ in range(5)]
            while len(MORSE[words[0][0]]) < 2:
                words[0] = call(rng)
            text = " ".join(words)
            marks, _ = keying(text, wpm)
            a0, b1 = marks[0][0], marks[-1][1]
            cases = [(f"start {L:g}", a0 - L * dit, b1 + 1.0, "start", L) for L in LEADS]
            cases += [(f"end {L:g}", a0 - 1.0, b1 + L * dit, "end", L) for L in LEADS]
            first = [m for m in marks if m[2] == (0, 0)]
            k = rng.randint(1, len(first) - 1)
            cases.append(("start inside a character", first[k][0] - 0.002, b1 + 1.0, "start", -1))
            for name, t0, t1, side, L in cases:
                x = render(marks, t0, t1, snr, nrng)
                hyp = decode(decs, x)
                hp = {n: head_probs(m, x) for n, m in heads.items()}
                for m, h in hyp.items():
                    w = words[0] if side == "start" else words[-1]
                    oc = classify(h, w, None, side == "start")
                    p = hp.get(m, (np.nan, np.nan))[0 if side == "start" else 1]
                    res[(m, name, snr)].append((oc, p))
                fo.write(json.dumps({"i": i, "case": name, "wpm": wpm, "snr": snr, "text": text, "hyp": hyp,
                                     "head": hp}) + "\n")
            fo.flush()
    models = list(decs)
    for side in ("start", "end"):
        print(f"\n### {side}: % edge character decoded (word intact) | mean p(word truncated) — by dits of silence")
        names = [f"{side} {L:g}" for L in LEADS] + (["start inside a character"] if side == "start" else [])
        print("| decoder | " + " | ".join(n.replace(side + " ", "") for n in names) + " |")
        print("| expected | " + " | ".join(
            ("drop+T" if L < 2 else "keep+T" if L < 5 else "keep") for L in LEADS) +
            (" | drop+T |" if side == "start" else " |"))
        for m in models:
            cells = []
            for n in names:
                v = res[(m, n, 20.0)] + res[(m, n, 6.0)]
                kept = 100 * np.mean([o == "intact" for o, _ in v]) if v else np.nan
                ps = [p for _, p in v if np.isfinite(p)]
                cells.append(f"{kept:.0f}" + (f" ({np.mean(ps):.2f})" if ps else ""))
            print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
