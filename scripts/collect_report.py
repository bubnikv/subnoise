"""One report of every model across every test: off air, false text, OK1HRA contest recall, bench, beam search.

    python -I scripts/collect_report.py --out runs/REPORT.md

Reads the summary.md tables the evaluation scripts write (runs/offair/*, runs/falsetext/*, runs/ok1hra/*,
runs/beam/*) and the bench CSVs (runs/eval/<name>.csv, the default groups, paired with e04.csv). A model appearing
in several runs of one test takes the most recent file; the source directory is listed. Local results only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs"


def tables(path: Path):
    """[(header cells, {first cell: row cells})] of the markdown tables in a file."""
    out, cur = [], None
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = (cells, {})
            elif not set("".join(cells)) <= set("-: "):
                cur[1][cells[0]] = cells
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def collect(glob: str, rows: list[str], skip_cols: int, label: bool | None = False):
    """{model: {row: (value, source)}} from the newest summary per model. label: only runs re-scored with the front
    end tuned to the labelled station (<run>_label, scripts/offair_retune.py), False: only the others, None: all."""
    res: dict = collections.defaultdict(dict)
    for p in sorted(RUNS.glob(glob), key=lambda p: p.stat().st_mtime):
        if label is not None and p.parent.name.endswith("_label") != label:
            continue
        for hdr, tab in tables(p):
            for j, m in enumerate(hdr[skip_cols:], skip_cols):
                for r in rows:
                    if r in tab and j < len(tab[r]):
                        res[m][r] = (tab[r][j], p.parent.name)
    return res


def bench_delta():
    from subnoise.eval.score import crossing

    def load(p):
        pts = collections.defaultdict(list)
        for r in csv.DictReader(open(p)):
            pts[(r["group"], r["condition"])].append(
                (float(r["snr500_db"]), int(r["payload_errors"]) / max(1, int(r["payload_chars"]))))
        return {k: crossing(v, 0.10) for k, v in pts.items()}
    ref_p = RUNS / "eval" / "e04.csv"
    if not ref_p.exists():
        return {}
    ref = load(ref_p)
    out = {}
    for p in sorted((RUNS / "eval").glob("*.csv")):
        n = p.stem
        if re.search(r"_(div|ph|pz|sh|st|smoke|fwg|buggy)|^p1_|^cwf_", n) or n == "e04":
            continue
        try:
            c = load(p)
        except Exception:
            continue
        d = [c[k] - ref[k] for k in ref if k in c and math.isfinite(c[k]) and math.isfinite(ref[k])]
        if len(d) >= 0.8 * len(ref):
            out[n] = (sum(d) / len(d), len(d))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(RUNS / "REPORT.md"))
    a = ap.parse_args()
    L = ["# Results across tests (scripts/collect_report.py)\n"]

    cut = collect("offair/*test*cut*/summary.md", ["all", "SNR<10"], 2)
    cut0 = collect("offair/*test*pad0*/summary.md", ["all", "SNR<10"], 2)
    pad = collect("offair/*test*pad1*/summary.md", ["all", "SNR<10"], 2)
    pads = collect("offair/*test*padshaped*/summary.md", ["all", "SNR<10"], 2)
    for k, v in cut0.items():
        cut.setdefault(k, {}).update(v)
    cutl = collect("offair/*test*cut*/summary.md", ["all", "SNR<10"], 2, label=True)
    for k, v in collect("offair/*test*pad0*/summary.md", ["all", "SNR<10"], 2, label=True).items():
        cutl.setdefault(k, {}).update(v)
    padl = collect("offair/*test*pad1*/summary.md", ["all", "SNR<10"], 2, label=True)
    ft = collect("falsetext/*/summary.md", ["real", "noiserec", "sim"], 2)
    ok = collect("ok1hra/*/summary.md", ["all", "SNR 10-19", "SNR < 10"], 4)
    models = sorted(set(cut) | set(pad) | set(pads) | set(ft) | set(ok))
    g = lambda d, m, r: d.get(m, {}).get(r, ("", ""))[0]                       # noqa: E731
    L += ["## Real air\n",
          "Off air: cw-morse1 test CER, all / below 10 dB (as cut; padded 1 s; padded shaped). False text per hour on "
          "real noise and noise recordings: call-shaped / exchange tokens / characters. OK1HRA: CW Skimmer's call "
          "copied, all / Skimmer SNR 10-19 (busts in brackets). Tuned to label: the same clips with the front end "
          "on the labelled station where the strongest peak is another signal (offair_retune.py; 2.8 % of clips).\n",
          "| model | as cut | padded | cut, tuned to label | padded, tuned to label | padded shaped | false text real | "
          "false text noiserec | OK1HRA all | OK1HRA 10-19 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        L.append(f"| {m} | {g(cut, m, 'all')} / {g(cut, m, 'SNR<10')} | {g(pad, m, 'all')} / {g(pad, m, 'SNR<10')} | "
                 f"{g(cutl, m, 'all')} / {g(cutl, m, 'SNR<10')} | {g(padl, m, 'all')} / {g(padl, m, 'SNR<10')} | "
                 f"{g(pads, m, 'all')} / {g(pads, m, 'SNR<10')} | {g(ft, m, 'real')} | {g(ft, m, 'noiserec')} | "
                 f"{g(ok, m, 'all')} | {g(ok, m, 'SNR 10-19')} |")
    L += ["\nSources (newest summary per model and test: an exploratory view; release comparisons need one paired "
          "run with a common clip set):\n"]
    for m in models:
        src = {name: d[m][r][1] for name, d, r in (("cut", cut, "all"), ("padded", pad, "all"), ("shaped", pads, "all"),
                                                  ("false text", ft, "real"), ("OK1HRA", ok, "all"))
               if m in d and r in d[m]}
        L.append(f"- {m}: " + ", ".join(f"{k} {v}" for k, v in src.items()))
    bd = bench_delta()
    if bd:
        L += ["\n## Simulated bench\n", "Mean 10 % CER crossing minus e04's over the default groups' conditions "
              "(negative = better than e04).\n", "| run | Δ dB vs e04 | conditions |", "|---|---|---|"]
        for n, (d, k) in sorted(bd.items(), key=lambda kv: kv[1][0]):
            L.append(f"| {n} | {d:+.2f} | {k} |")
    for p in sorted(RUNS.glob("beam/*/summary.md")):
        L += [f"\n## Beam search: {p.parent.name}\n", p.read_text().split("\n", 1)[1].strip()]
    text = "\n".join(L) + "\n"
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
