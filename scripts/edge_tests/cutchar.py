"""How decoders handle characters at the audio's edges: controlled synthetic Morse (exact element timing), 8 kHz.

Variants of each transmission (5 words, the first / last word the one scored):
  pad        1 s of noise before the first and after the last mark
  tight      the audio starts 2 ms before the first mark and ends 2 ms after the last (characters intact)
  trunc_s    the audio starts inside the first character, 2 ms before its element k (k = 1 .. n-1): the
             first elements are lost, the visible rest is element pattern P (a valid character R or none)
  trunc_e    the audio ends inside the last character, 2 ms after its element k-1 (the last elements lost)
  midmark_s  the audio starts in the middle of the first character's first element (a dah becomes a shorter mark)
Outcome of the scored word: intact (the reference word), dropped (the word without the cut character), remainder
(the cut character read as R, the visible pattern), other.
"""
import json, sys, random, collections
import numpy as np
sys.path[:0] = ["/home/bubnik/src/subnoise", "/home/bubnik/src/subnoise/scripts"]
import torch
torch.set_num_threads(2)
import decode_wav as dw
from eval_offair import load_models, norm
from subnoise.eval.decoder import WIDE, Decoder, over_mag
from subnoise.features import stft_complex

MORSE = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....", "I": "..",
         "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
         "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
         "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
         "7": "--...", "8": "---..", "9": "----.", "/": "-..-.", "?": "..--.."}
INV = {v: k for k, v in MORSE.items()}
WORDS = ["CQ", "TEST", "DE", "UR", "RST", "5NN", "TU", "NAME", "QTH", "73", "GM", "ES", "FB", "OP", "WX", "RIG", "ANT"]
FS, F0 = 8000, 700.0


def call(rng):
    p = rng.choice(["K", "W", "N", "OK", "DL", "G", "F", "I", "SP", "OH", "VE", "JA", "UA", "PA", "ON"])
    return p + str(rng.randint(0, 9)) + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(1, 3)))


def keying(text, wpm):
    """[(start_s, end_s, char_index, element_index)] marks and the total length."""
    u = 1.2 / wpm
    t, marks = 0.0, []
    for wi, w in enumerate(text.split()):
        for ci, ch in enumerate(w):
            for ei, e in enumerate(MORSE[ch]):
                d = u if e == "." else 3 * u
                marks.append((t, t + d, (wi, ci), ei))
                t += d + u
            t += 2 * u                       # letter gap 3 u
        t += 4 * u                           # word gap 7 u
    return marks, t


def render(marks, t0, t1, snr_db, rng):
    """audio from t0 to t1 (s, mark time axis), raised-cosine edges 5 ms, white noise at SNR500 snr_db."""
    n = int(round((t1 - t0) * FS))
    t = t0 + np.arange(n) / FS
    env = np.zeros(n)
    r = 0.005
    for a, b, *_ in marks:
        m = (t >= a - r) & (t <= b + r)
        tt = t[m]
        e = np.clip(np.minimum(tt - (a - r), (b + r) - tt) / (2 * r), 0, 1)
        env[m] = np.maximum(env[m], 0.5 - 0.5 * np.cos(np.pi * e))
    x = env * np.sin(2 * np.pi * F0 * t)
    sig_p = 0.5                                       # power of the unit sine while keyed
    noise_p = sig_p / 10 ** (snr_db / 10) * (FS / 2) / 500.0    # SNR in 500 Hz
    return (x + rng.normal(0, np.sqrt(noise_p), n)).astype(np.float32)


def decode(decs, x):
    y_t = dw.to_tile_rate(x, FS, F0)
    z = stft_complex(y_t, WIDE)
    mag = np.abs(z).astype(np.float32)
    out = {}
    for name, d in decs.items():
        if isinstance(d, Decoder):
            out[name] = norm("".join(t for _, t in d.decode_timed(z if d.wants_complex else (over_mag(y_t, d.short_win) if getattr(d, "short_win", 0) else mag))))
        else:
            out[name] = norm(d.decode(x, FS, F0))
    return out


def classify(hyp, word, rest_char, at_start):
    toks = hyp.split()
    if not toks:
        return "nothing"
    h = toks[0] if at_start else toks[-1]
    if h == word:
        return "intact"
    cut = word[1:] if at_start else word[:-1]
    if cut and h == cut:
        return "dropped"
    if rest_char and h == ((rest_char + cut) if at_start else (cut + rest_char)):
        return "remainder"
    return "other"


def main():
    n_tx, out = int(sys.argv[1]), sys.argv[2]
    specs = sys.argv[3:]
    decs = load_models(specs)
    rng = random.Random(1)
    nrng = np.random.default_rng(1)
    res = collections.defaultdict(collections.Counter)
    with open(out, "w") as fo:
        for i in range(n_tx):
            wpm = rng.choice([18, 25, 32])
            snr = rng.choice([20.0, 6.0])
            words = [call(rng) if rng.random() < 0.5 else rng.choice(WORDS) for _ in range(5)]
            # scored characters need >= 2 elements so that a truncation exists
            while len(MORSE[words[0][0]]) < 2:
                words[0] = call(rng)
            while len(MORSE[words[-1][-1]]) < 2:
                words[-1] = call(rng)
            text = " ".join(words)
            marks, total = keying(text, wpm)
            first = [m for m in marks if m[2] == (0, 0)]
            lw = len(words) - 1
            last = [m for m in marks if m[2] == (lw, len(words[-1]) - 1)]
            a0, b1 = marks[0][0], marks[-1][1]
            cases = {"pad": (a0 - 1.0, b1 + 1.0, None, None), "tight": (a0 - 0.002, b1 + 0.002, None, None)}
            k = rng.randint(1, len(first) - 1)
            pat = MORSE[words[0][0]][k:]
            cases["trunc_s"] = (first[k][0] - 0.002, b1 + 1.0, INV.get(pat), True)
            k2 = rng.randint(1, len(last) - 1)
            pat2 = MORSE[words[-1][-1]][:k2]
            cases["trunc_e"] = (a0 - 1.0, last[k2 - 1][1] + 0.002, INV.get(pat2), False)
            f0 = first[0]
            cases["midmark_s"] = (0.5 * (f0[0] + f0[1]), b1 + 1.0, None, True)
            for cname, (t0, t1, rest, at_start) in cases.items():
                x = render(marks, t0, t1, snr, nrng)
                hyp = decode(decs, x)
                for m, h in hyp.items():
                    if cname in ("pad", "tight"):
                        oc = classify(h, words[0], None, True) + "|" + classify(h, words[-1], None, False)
                        res[(m, cname + "_start", snr)][oc.split("|")[0]] += 1
                        res[(m, cname + "_end", snr)][oc.split("|")[1]] += 1
                    else:
                        w = words[0] if at_start else words[-1]
                        res[(m, cname, snr)][classify(h, w, rest, at_start)] += 1
                fo.write(json.dumps({"i": i, "case": cname, "wpm": wpm, "snr": snr, "text": text, "hyp": hyp}) + "\n")
            fo.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1} transmissions", flush=True)
    print(json.dumps({"|".join(map(str, k)): dict(v) for k, v in res.items()}))


if __name__ == "__main__":
    main()
