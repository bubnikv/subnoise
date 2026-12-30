"""Error types on the bench's slow fading conditions (fading_speed, 12 WPM) at high SNR, per model (windowed, as the bench)."""
import os, sys, collections
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
sys.path.insert(0, "/home/bubnik/src/subnoise"); sys.path.insert(0, "/home/bubnik/src/subnoise/scripts")
import torch; torch.set_num_threads(2)
from subnoise.eval.conditions import conditions
from subnoise.eval.decoder import WIDE, Decoder
from subnoise.eval.stitch import StitchCfg
from subnoise.eval.overs import render_over, snr500_amplitude
from subnoise.eval.score import payload_errors
from subnoise.features import stft_complex
import eval_bench as eb
C = conditions()
want = [i for i, c in enumerate(C) if c.group == "fading_speed" and "12 WPM" in c.label]
N = int(sys.argv[1]); models = sys.argv[2:]
def ops(r, h):
    n, m = len(r), len(h); D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + (r[i-1] != h[j-1]))
    i, j, out = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i-1, j-1] + (r[i-1] != h[j-1]):
            if r[i-1] != h[j-1]: out.append(("sub", r[i-1], h[j-1]))
            i, j = i - 1, j - 1
        elif i and D[i, j] == D[i-1, j] + 1: out.append(("del", r[i-1], "")); i -= 1
        else: out.append(("ins", "", h[j-1])); j -= 1
    return out
data = []
for ci in want:
    c = C[ci]
    for s in range(N):
        ov = render_over(c, s)
        S, Nn = stft_complex(ov.signal, WIDE), stft_complex(ov.noise, WIDE)
        snr = c.snrs[-1]
        data.append((c.label, s, np.abs(snr500_amplitude(snr) * S + Nn).astype(np.float32), ov.payload, ov.ref, c.fixed_bin))
print("conditions", [C[i].label for i in want], "top snr", C[want[0]].snrs[-1], "overs", len(data), flush=True)
class A: pass
for name in models:
    a = A(); a.onnx = name if name.endswith(".onnx") else None; a.ckpt = None if a.onnx else f"checkpoints/{name}/best.pt"
    dec = Decoder(eb.load_model(a).eval(), stitch=StitchCfg(1.0, 2.0, 3.0, space_bias=float(os.environ.get("SPB", 0)), blank_bias=float(os.environ.get("BLB", 0)), word_gate=float(os.environ.get("WG", 0)), word_gate_ctx_s=3.0))
    hyps = dec.decode_many([d[2] for d in data], [d[5] for d in data])
    cnt, chars, errs, ex = collections.Counter(), 0, 0, []
    for d, h in zip(data, hyps):
        chars += len(d[3]); e = payload_errors(d[3], h); errs += e
        for o in ops(d[3], h.strip()):
            k = o[0] + ("_space" if " " in (o[1] + o[2]) else "")
            cnt[k] += 1
        if e and len(ex) < 3: ex.append((d[3], h.strip()))
    print(f"\n== {name}: payload CER {100*errs/chars:.2f} % ({errs}/{chars}); edit ops vs payload: {dict(cnt)}")
    for r, h in ex: print(f"   REF {r}\n   HYP {h}")
