"""How much noise before the first mark / after the last mark each decoder needs to keep an intact edge character.
Synthetic Morse as cutchar.py; lead (tail) swept 0-1000 ms with the other side padded 1 s."""
import json, sys, random, collections
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from cutchar import MORSE, call, WORDS, keying, render, decode, classify, load_models
LEADS = [0.002, 0.010, 0.025, 0.050, 0.100, 0.200, 0.400, 1.000]
n_tx, out = int(sys.argv[1]), sys.argv[2]
decs = load_models(sys.argv[3:])
rng, nrng = random.Random(7), np.random.default_rng(7)
res = collections.defaultdict(collections.Counter)
with open(out, "w") as fo:
    for i in range(n_tx):
        wpm, snr = rng.choice([18, 25, 32]), rng.choice([20.0, 6.0])
        words = [call(rng) if rng.random() < 0.5 else rng.choice(WORDS) for _ in range(5)]
        text = " ".join(words)
        marks, _ = keying(text, wpm)
        a0, b1 = marks[0][0], marks[-1][1]
        for L in LEADS:
            for side in ("start", "end"):
                t0, t1 = (a0 - L, b1 + 1.0) if side == "start" else (a0 - 1.0, b1 + L)
                hyp = decode(decs, render(marks, t0, t1, snr, nrng))
                for m, h in hyp.items():
                    ok = classify(h, words[0] if side == "start" else words[-1], None, side == "start") == "intact"
                    res[(m, side, snr, L)][ok] += 1
                fo.write(json.dumps({"i": i, "lead": L, "side": side, "snr": snr, "wpm": wpm, "text": text, "hyp": hyp}) + "\n")
models = list(decs)
for side in ("start", "end"):
    for snr in (20.0, 6.0):
        print(f"\n{side}, SNR500 {snr:.0f} dB: % of edge words intact by ms of noise {'before the first' if side == 'start' else 'after the last'} mark")
        print("| decoder | " + " | ".join(f"{int(L*1000)} ms" for L in LEADS) + " |")
        for m in models:
            print(f"| {m} | " + " | ".join(f"{100*res[(m,side,snr,L)][True]/max(1,sum(res[(m,side,snr,L)].values())):.0f}" for L in LEADS) + " |")
