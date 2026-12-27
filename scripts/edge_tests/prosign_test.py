"""What decoders print for prosigns sent as one character (no letter gap: <AR> = .-.-.), synthetic Morse at 8 kHz.

    python -I scripts/edge_tests/prosign_test.py 20 out.jsonl e04=onnx:ref/deepcw-engine/model_narrow.onnx ...

Each transmission: "CQ DE <call> <PROSIGN> <call>" style lines with one prosign word between two ordinary words;
reported per decoder and prosign: what appears between the neighbouring words (raw, before any normalisation),
counted over transmissions.
"""
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cutchar import FS, F0, MORSE, call, load_models, render  # noqa: E402
import decode_wav as dw  # noqa: E402
from subnoise.eval.decoder import WIDE, Decoder  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

PROSIGNS = {"<AR>": ".-.-.", "<SK>": "...-.-", "<BT>": "-...-", "<KN>": "-.--.", "<BK>": "-...-.-", "<AS>": ".-..."}


def keying(words, wpm):
    """words: lists of Morse codes; -> marks [(a, b, ...)]."""
    u = 1.2 / wpm
    t, marks = 0.0, []
    for w in words:
        for code in w:
            for e in code:
                d = u if e == "." else 3 * u
                marks.append((t, t + d, None, None))
                t += d + u
            t += 2 * u
        t += 4 * u
    return marks


def raw_decode(decs, x):
    z = stft_complex(dw.to_tile_rate(x, FS, F0), WIDE)
    mag = np.abs(z).astype(np.float32)
    out = {}
    for name, d in decs.items():
        if isinstance(d, Decoder):
            out[name] = "".join(t for _, t in d.decode_timed(z if d.wants_complex else mag))
        else:
            out[name] = d.decode(x, FS, F0)
    return " ".join(str(out[name]).upper().split()) if False else {k: " ".join(str(v).upper().split()) for k, v in out.items()}


def main():
    n_tx, out = int(sys.argv[1]), sys.argv[2]
    decs = load_models(sys.argv[3:])
    rng, nrng = random.Random(5), np.random.default_rng(5)
    res = collections.defaultdict(collections.Counter)
    with open(out, "w") as fo:
        for i in range(n_tx):
            for ps, code in PROSIGNS.items():
                wpm, snr = rng.choice([18, 25, 32]), rng.choice([20.0, 6.0])
                a, b = call(rng), call(rng)
                words = ["CQ", "DE", a, ps, b, "K"]
                codes = [[PROSIGNS[w]] if w in PROSIGNS else [MORSE[c] for c in w] for w in words]
                marks = keying(codes, wpm)
                x = render(marks, marks[0][0] - 1.0, marks[-1][1] + 1.0, snr, nrng)
                hyp = raw_decode(decs, x)
                for m, h in hyp.items():
                    toks = h.split()
                    got = "<?>"
                    if a in toks and b in toks and toks.index(b) > toks.index(a):
                        got = " ".join(toks[toks.index(a) + 1:toks.index(b)]) or "(nothing)"
                    elif a in h and b in h:
                        got = h[h.index(a) + len(a):h.index(b)].strip() or "(nothing)"
                    res[(m, ps)][got] += 1
                fo.write(json.dumps({"i": i, "prosign": ps, "wpm": wpm, "snr": snr, "a": a, "b": b, "hyp": hyp}) + "\n")
    for m in decs:
        print(f"\n### {m}")
        for ps in PROSIGNS:
            c = res[(m, ps)]
            n = sum(c.values())
            print(f"  {ps} {PROSIGNS[ps]:8s}: " + ", ".join(f"{k!r} {100 * v / n:.0f} %" for k, v in c.most_common(4)))


if __name__ == "__main__":
    main()
