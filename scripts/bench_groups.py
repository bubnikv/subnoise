"""Per-group synthetic-bench 10 % thresholds from runs/eval/<name>.txt, paired against a reference model
(conditions finite in both); e04 (dcw2n column) as the absolute anchor."""
import re, sys, math
from collections import defaultdict
R = "/home/bubnik/src/subnoise/runs/eval/"
def parse(n):
    out, g, on = {}, None, False
    for l in open(R + n + ".txt"):
        if "condition" in l and "dcw2n" in l: on = True; continue
        if not on: continue
        m = re.match(r"\s+\[(.+)\]\s*$", l)
        if m: g = m.group(1); continue
        p = re.split(r"\s{2,}", l.strip())
        if len(p) < 4 or g is None: continue
        try: out[(g, p[0])] = (float(p[1]), float(p[2]))
        except ValueError: continue
    return out
ref, models = sys.argv[1], sys.argv[2:]
D = {n: parse(n) for n in [ref] + models}
groups = []
for k in D[ref]:
    if k[0] not in groups: groups.append(k[0])
print(f"{'group':14s} {'n':>3s} {'e04':>6s} {ref[:14]:>14s} " + " ".join(f"{m[:16]:>16s}" for m in models))
tot = defaultdict(list)
for g in groups + ["ALL"]:
    keys = [k for k in D[ref] if (g == "ALL" or k[0] == g)]
    def fin(n, k): v = D[n].get(k); return v is not None and math.isfinite(v[0])
    kk = [k for k in keys if fin(ref, k) and math.isfinite(D[ref][k][1])]
    if not kk: continue
    e = sum(D[ref][k][1] for k in kk) / len(kk); r = sum(D[ref][k][0] for k in kk) / len(kk)
    cells = []
    for m in models:
        km = [k for k in kk if fin(m, k)]
        d = sum(D[m][k][0] - D[ref][k][0] for k in km) / len(km) if km else float("nan")
        cells.append(f"{d:+7.2f} ({len(km):2d})  ")
    print(f"{g:14s} {len(kk):3d} {e:6.2f} {r:14.2f} " + " ".join(f"{c:>16s}" for c in cells))
