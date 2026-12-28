"""Emission timing of teachers vs the streaming student on real windows: per agreed character, the onset frame of
its greedy CTC run in each model; distribution of (teacher - student) offsets."""
import sys, glob, numpy as np, torch
sys.path[:0] = ["/home/bubnik/src/subnoise", "/home/bubnik/src/subnoise/scripts"]
torch.set_num_threads(2)
from kd_posteriors import load_teacher
from subnoise.config import BLANK_INDEX, SPACE_INDEX
def runs(top):
    out, prev = [], -1
    for t, c in enumerate(top):
        if c != prev and c not in (BLANK_INDEX, SPACE_INDEX): out.append((int(c), t))
        prev = c
    return out
names = sys.argv[1:]
models = {n: load_teacher(f"checkpoints/{n}/best.pt", "cpu")[0] for n in names}
files = sorted(glob.glob("/mnt/data/subnoise/derived/ok1hra_unl_r/*.npz"))[::6][:12]
offs = {n: [] for n in names[1:]}; nw = agree = 0
for f in files:
    x = np.load(f)["feats"][:200].astype(np.float32)
    tops = {}
    with torch.no_grad():
        for n, m in models.items():
            tops[n] = m(torch.from_numpy(x)).argmax(-1).numpy()
    for i in range(len(x)):
        nw += 1
        r0 = runs(tops[names[0]][i])
        if len(r0) < 3: continue
        for n in names[1:]:
            r1 = runs(tops[n][i])
            import difflib
            sm = difflib.SequenceMatcher(a=[c for c, _ in r0], b=[c for c, _ in r1], autojunk=False)
            for blk in sm.get_matching_blocks():
                if blk.size >= 3:                      # runs of >= 3 agreed characters
                    offs[n] += [r1[blk.b + q][1] - r0[blk.a + q][1] for q in range(blk.size)]
for n, o in offs.items():
    o = np.array(o)
    print(f"{n} - {names[0]}: {len(o)} characters, offset frames (30 ms) mean {o.mean():+.2f}, median {np.median(o):+.0f}, "
          f"p10 {np.percentile(o,10):+.0f}, p90 {np.percentile(o,90):+.0f}; |offset| <= 1 frame: {100*np.mean(np.abs(o)<=1):.0f} %")
