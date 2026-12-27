import json, sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from cutchar import MORSE, INV, classify, keying
R = [json.loads(l) for l in open(sys.argv[1])]
# the truncation point is random per transmission: recover it from the trunc rows' hyp is not possible; recompute
import random
res = collections.defaultdict(collections.Counter)
rng = random.Random(1)   # same draws as cutchar.py's main for words / k
from cutchar import call, WORDS
byi = collections.defaultdict(dict)
for r in R: byi[r["i"]][r["case"]] = r
for i in sorted(byi):
    wpm = rng.choice([18, 25, 32]); snr = rng.choice([20.0, 6.0])
    words = [call(rng) if rng.random() < 0.5 else rng.choice(WORDS) for _ in range(5)]
    while len(MORSE[words[0][0]]) < 2: words[0] = call(rng)
    while len(MORSE[words[-1][-1]]) < 2: words[-1] = call(rng)
    text = " ".join(words); assert text == byi[i]["pad"]["text"], (text, byi[i]["pad"]["text"])
    marks, _ = keying(text, wpm)
    first = [m for m in marks if m[2] == (0, 0)]; lw = len(words) - 1
    last = [m for m in marks if m[2] == (lw, len(words[-1]) - 1)]
    k = rng.randint(1, len(first) - 1); rest_s = INV.get(MORSE[words[0][0]][k:])
    k2 = rng.randint(1, len(last) - 1); rest_e = INV.get(MORSE[words[-1][-1]][:k2])
    for case, r in byi[i].items():
        for m, h in r["hyp"].items():
            if case in ("pad", "tight"):
                res[(m, case + " start", snr)][classify(h, words[0], None, True)] += 1
                res[(m, case + " end", snr)][classify(h, words[-1], None, False)] += 1
            elif case == "trunc_s":
                res[(m, "truncated start" + ("" if rest_s else " (rest invalid)"), snr)][classify(h, words[0], rest_s, True)] += 1
            elif case == "trunc_e":
                res[(m, "truncated end" + ("" if rest_e else " (rest invalid)"), snr)][classify(h, words[-1], rest_e, False)] += 1
            else:
                res[(m, "start mid-mark", snr)][classify(h, words[0], None, True)] += 1
models = list(R[0]["hyp"])
cases = ["pad start", "tight start", "pad end", "tight end", "truncated start", "truncated end", "start mid-mark"]
print(f"{len(byi)} transmissions")
for snr in (20.0, 6.0):
    print(f"\n### SNR500 {snr:.0f} dB: intact / dropped / remainder / nothing / other (%)")
    print("| case | n | " + " | ".join(models) + " |")
    for c in cases:
        n = sum(res[(models[0], c, snr)].values())
        if not n: continue
        cells = []
        for m in models:
            v = res[(m, c, snr)]; t = sum(v.values())
            cells.append(" / ".join(f"{100*v[o]/t:.0f}" for o in ("intact", "dropped", "remainder", "nothing", "other")))
        print(f"| {c} | {n} | " + " | ".join(cells) + " |")
