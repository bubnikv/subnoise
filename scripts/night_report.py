"""The morning report of a night queue: one page from the eval CSVs (runs/eval/<name>.csv) that exist.

    python scripts/night_report.py                      # tonight's names (runs/run6.sh + runs/run10.sh)
    python scripts/night_report.py --out runs/night_report.md

Sections:
1. Noise yardsticks: the bench's own sampling noise (run5a vs run5a_s1000: same model, other test overs)
   and the seed spread (the pairs of runs differing only in seed).
2. Runs against the reference (run5a): mean SNR500 difference at 10 % CER per group; a verdict only when
   every seed of a change agrees in sign and their mean is beyond the noise threshold.
3. The pauses group: mean payload CER at SNR500 >= +10 dB (word-space errors are floors, not crossings).
4. The silence word-gap rule: per model, the blank rule against each threshold (high-SNR CER and crossing).
5. Short exchanges (the "short" group, <name>_sh.csv): 10 % crossing of the payload CER and of the strict
   CER (false text in the noise counts), and the strict CER at SNR500 >= +10 dB.
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from subnoise.eval.score import crossing  # noqa: E402

# a change = its seed replicates (one change each against REF)
CHANGES = {
    "long pauses (A)": ["run6a", "run6b"],
    "dropout off (A)": ["run7", "run7b"],
    "width 128 (B)": ["run8", "run8b"],
    "B1 running norm (B)": ["run9", "run9b"],
    "short messages (A)": ["run12"],
    "clips cut tight at an edge (A)": ["run15_edge"],
    "streaming, all pieces (B)": ["run13_s4"],
    "band attention 3 s / 0.5 s (B)": ["run13_s3"],
    "relative position bias (B)": ["run13_s2a"],
    "relative bias + edge taper (B)": ["run13_s2b"],
    "BatchNorm front end (B)": ["run13_s1"],
    "coherent input C1, log-polar (B)": ["run14_c1", "run14_c1b"],
    "coherent bank C2 (B)": ["run14_c2"],
}
REF = "run5a"
OTHERS = ["e04_st", "run2b_st"]
STREAMED = ["run13_s4_stream"]   # decoded as one stream (no windows): shown in the table, no verdict
PAUSES = ["e04_pz", "run2b_pz", "run5a_pz"]
SWEEP_MODELS = ["run5a", "run6a", "run7"]
PHASE_MODELS = ["e04_ph", "run5a_ph", "run7_ph", "run8_ph", "run12", "run8b", "run13_s4", "run14_c1",
                "run14_c1_scr", "run14_c2", "run14_c2_scr", "run14_c1b"]
SHORT = ["e04_sh", "run5a_sh", "run7_sh", "run8_sh", "run5a_sh_sil", "run8_sh_sil", "run12_sh", "run8b_sh",
         "run13_s4_sh", "run13_s4_sh_stream", "run13_s3_sh", "run13_s2a_sh", "run13_s2b_sh", "run13_s1_sh"]
THRESHOLDS = ["0.8", "1.2", "1.6", "2.0"]
HIGH_SNR = 10.0


def load(d: Path, name: str):
    p = d / f"{name}.csv"
    if not p.exists():
        return None
    out = collections.OrderedDict()
    with open(p) as f:
        for r in csv.DictReader(f):
            k = (r["group"], r["condition"])
            n, e = int(r["payload_chars"]), int(r["payload_errors"])
            fe = int(r["full_errors"]) if r.get("full_errors") else None
            out.setdefault(k, []).append((float(r["snr500_db"]), e / n if n else 0.0, n, e, fe))
    return out


def cross(pts) -> float:
    return crossing(sorted((p[0], p[1]) for p in pts), 0.10)


def cross_strict(pts) -> float:
    if any(p[4] is None for p in pts):
        return float("nan")
    return crossing(sorted((p[0], p[4] / p[2] if p[2] else 0.0) for p in pts), 0.10)


def high_strict(pts) -> float:
    n = sum(p[2] for p in pts if p[0] >= HIGH_SNR)
    if not n or any(p[4] is None for p in pts):
        return float("nan")
    return sum(p[4] for p in pts if p[0] >= HIGH_SNR) / n


def high_cer(pts) -> float:
    """Payload CER pooled over the points at SNR500 >= HIGH_SNR."""
    n = sum(p[2] for p in pts if p[0] >= HIGH_SNR)
    return sum(p[3] for p in pts if p[0] >= HIGH_SNR) / n if n else float("nan")


def group_diffs(a, b):
    """-> {group: [crossing(a) - crossing(b)]} over the conditions both have and both cross."""
    out = collections.defaultdict(list)
    for k in a:
        if k in b:
            x, y = cross(a[k]), cross(b[k])
            if not (math.isnan(x) or math.isnan(y)):
                out[k[0]].append(x - y)
    return out


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def all_mean(g):
    return mean([x for v in g.values() for x in v])


def fmt(x, spec="+.2f"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def report(d: Path) -> str:
    L: list[str] = []
    data = {}

    def get(n):
        if n not in data:
            data[n] = load(d, n)
        return data[n]

    ref = get(REF)
    if ref is None:
        return f"no {REF}.csv in {d}"

    # ---- 1. noise
    L.append("## 1. Noise yardsticks (SNR500 at 10 % CER, mean over the conditions both cross)\n")
    bench = None
    if get(f"{REF}_s1000"):
        g = group_diffs(get(f"{REF}_s1000"), ref)
        bench = abs(all_mean(g))
        sd = math.sqrt(mean([(x - all_mean(g)) ** 2 for v in g.values() for x in v]))
        L.append(f"- **Bench sampling noise** ({REF} on other test overs): mean {all_mean(g):+.2f} dB; per condition "
                 f"SD {sd:.2f} dB; largest group mean " +
                 f"{max((abs(mean(v)), k) for k, v in g.items())[0]:.2f} dB ({max((abs(mean(v)), k) for k, v in g.items())[1]})")
    else:
        L.append(f"- Bench sampling noise: no {REF}_s1000.csv yet")
    seed_spreads = []
    for ch, runs in CHANGES.items():
        have = [r for r in runs if get(r)]
        if len(have) >= 2:
            s = abs(all_mean(group_diffs(get(have[0]), get(have[1]))))
            seed_spreads.append(s)
            L.append(f"- Seed spread, {ch}: {have[0]} vs {have[1]} {s:.2f} dB")
    thr = max([0.2] + ([2 * bench] if bench is not None else []) + seed_spreads)
    L.append(f"- **Threshold used for verdicts: {thr:.2f} dB** (max of 0.2, 2 x bench noise, the seed spreads)\n")

    # ---- 2. runs vs ref
    L.append(f"## 2. Against {REF} (dB, negative = better; groups where both cross)\n")
    names = [n for n in OTHERS if get(n)] + [r for runs in CHANGES.values() for r in runs if get(r)] + \
        [n for n in STREAMED if get(n)]
    groups = list(dict.fromkeys(k[0] for k in ref))
    L.append("| run | " + " | ".join(groups) + " | all |")
    L.append("|---|" + "---|" * (len(groups) + 1))
    per_run = {}
    for n in names:
        g = group_diffs(get(n), ref)
        per_run[n] = all_mean(g)
        L.append(f"| {n} | " + " | ".join(fmt(mean(g.get(gr, []))) for gr in groups) + f" | **{fmt(all_mean(g))}** |")
    L.append("")
    for ch, runs in CHANGES.items():
        v = [per_run[r] for r in runs if r in per_run and not math.isnan(per_run[r])]
        if not v:
            L.append(f"- {ch}: not run")
            continue
        m = mean(v)
        agree = all(x < 0 for x in v) or all(x > 0 for x in v)
        if len(v) < len(runs):
            verdict = "one seed only: indicative" + (" (beyond threshold)" if abs(m) > thr else " (within noise)")
        elif agree and abs(m) > thr:
            verdict = "**better**" if m < 0 else "**worse**"
        else:
            verdict = "no effect beyond noise"
        L.append(f"- {ch}: " + ", ".join(f"{r} {per_run[r]:+.2f}" for r in runs if r in per_run) +
                 f" → mean {m:+.2f} dB: {verdict}")
    L.append("")

    # ---- 3. pauses
    L.append(f"## 3. Pauses group: payload CER at SNR500 >= +{HIGH_SNR:.0f} dB (%)\n")
    pz = [n for n in PAUSES if get(n)] + [r for runs in CHANGES.values() for r in runs
                                          if get(r) and any(k[0] == "pauses" for k in get(r))]
    if pz:
        conds = [k for k in get(pz[-1]) if k[0] == "pauses"]
        L.append("| condition | " + " | ".join(pz) + " |")
        L.append("|---|" + "---|" * len(pz))
        for k in conds:
            L.append(f"| {k[1]} | " + " | ".join(fmt(100 * high_cer(get(n)[k]), ".2f") if k in get(n) else "—"
                                                 for n in pz) + " |")
    else:
        L.append("no pauses results yet")
    L.append("")

    # ---- 4. silence sweep
    L.append(f"## 4. Silence word-gap rule (20 overs; CER at >= +{HIGH_SNR:.0f} dB and mean 10 % crossing)\n")
    for m in SWEEP_MODELS:
        base = get(f"{m}_blk20")
        if not base:
            continue
        L.append(f"**{m}**\n")
        rules = [("blank 2.01 s", base)] + [(f"silence {t} s", get(f"{m}_sil{t}")) for t in THRESHOLDS
                                            if get(f"{m}_sil{t}")]
        grs = list(dict.fromkeys(k[0] for k in base))
        L.append("| rule | " + " | ".join(f"{g} CER" for g in grs) + " | " +
                 " | ".join(f"{g} 10 %" for g in grs) + " |")
        L.append("|---|" + "---|" * (2 * len(grs)))
        best = None
        for label, dd in rules:
            cer = {g: mean([high_cer(v) for k, v in dd.items() if k[0] == g]) for g in grs}
            cx = {g: mean([c for c in (cross(v) for k, v in dd.items() if k[0] == g) if not math.isnan(c)]) for g in grs}
            L.append(f"| {label} | " + " | ".join(fmt(100 * cer[g], ".2f") for g in grs) + " | " +
                     " | ".join(fmt(cx[g], ".1f") for g in grs) + " |")
            score = mean(list(cer.values()))
            if label != "blank 2.01 s" and (best is None or score < best[0]):
                best = (score, label)
        if best:
            L.append(f"\nlowest mean high-SNR CER: {best[1]} ({100 * best[0]:.2f} %)\n")

    # ---- 5. short exchanges
    sh = [n for n in SHORT if get(n)]
    L.append(f"## 5. Short exchanges: 10 % crossing payload / strict (dB), strict CER at >= +{HIGH_SNR:.0f} dB (%)\n")
    if sh:
        conds = [k for k in get(sh[0]) if k[0] == "short"]
        L.append("| condition | " + " | ".join(sh) + " |")
        L.append("|---|" + "---|" * len(sh))
        for k in conds:
            L.append(f"| {k[1]} | " + " | ".join(
                f"{fmt(cross(get(n)[k]), '.1f')} / {fmt(cross_strict(get(n)[k]), '.1f')} / "
                f"{fmt(100 * high_strict(get(n)[k]), '.2f')}" if k in get(n) else "—" for n in sh) + " |")
        L.append("| **mean** | " + " | ".join(
            f"{fmt(mean([c for c in (cross(v) for k, v in get(n).items() if k[0] == 'short') if not math.isnan(c)]), '.1f')} / "
            f"{fmt(mean([c for c in (cross_strict(v) for k, v in get(n).items() if k[0] == 'short') if not math.isnan(c)]), '.1f')} / "
            f"{fmt(100 * mean([high_strict(v) for k, v in get(n).items() if k[0] == 'short']), '.2f')}" for n in sh) + " |")
    else:
        L.append("no short-exchange results yet")

    # ---- 6. phase stresses and selectivity
    L.append("\n## 6. Phase stresses and selectivity: SNR500 at 10 % CER (dB; — never below 10 %)\n")
    pm = [n for n in PHASE_MODELS if get(n) and any(k[0] in ("phase", "selectivity") for k in get(n))]
    if pm:
        conds = list(dict.fromkeys(k for n in pm for k in get(n) if k[0] in ("phase", "selectivity")))
        L.append("| condition | " + " | ".join(pm) + " |")
        L.append("|---|" + "---|" * len(pm))
        for k in conds:
            L.append(f"| {k[0]}: {k[1]} | " + " | ".join(fmt(cross(get(n)[k]), ".1f") if k in get(n) else "·"
                                                         for n in pm) + " |")
        L.append("\n*_scr: each frame's phase scrambled; a coherent model that uses the phase gets worse there.")
    else:
        L.append("no phase or selectivity results yet")

    # ---- 7. diversity baselines
    L.append("\n## 7. Diversity (2 antennas): SNR500 per antenna at 10 % CER (dB)\n")
    dv = [f"{m}_div_{c}" for m in ("e04", "run5a", "run8") for c in ("ant0", "power", "oracle")]
    dv = [n for n in dv if get(n)]
    if dv:
        conds = list(dict.fromkeys(k for n in dv for k in get(n)))
        L.append("| condition | " + " | ".join(n.replace("_div_", " ") for n in dv) + " |")
        L.append("|---|" + "---|" * len(dv))
        for k in conds:
            L.append(f"| {k[1]} | " + " | ".join(fmt(cross(get(n)[k]), ".1f") if k in get(n) else "·" for n in dv) + " |")
        L.append("\nant0: antenna 1 alone; power: the power sum (no phase); oracle: maximal-ratio combining with the "
                 "true gains (the ceiling a coherent diversity model aims at).")
    else:
        L.append("no diversity results yet")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=str(ROOT / "runs/eval"))
    ap.add_argument("--out")
    a = ap.parse_args()
    text = "# Night report\n\n" + report(Path(a.dir))
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
