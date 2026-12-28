"""Summarise scripts/station_study.py output, stratified by SNR so weak stations weigh as much as strong ones.

    python -I scripts/station_study_report.py runs/station_study/v1/contest.jsonl runs/station_study/v1/ordinary.jsonl

Per set and SNR500 stratum (3-6, 6-10, 10-20, >= 20 dB): count, keying (WPM, dah/dit, timing CV), coherence within
marks (10 / 20 / 40 / 80 ms), coherence across element / letter / word gaps, frequency jitter, drift within the
over and chirp; "hard" shares (poor coherence, sloppy keying, unstable frequency). Pooled rows weight each stratum
equally. Long-term drift: overs within +-25 Hz and 10 min of each other (same piece) are linked into tracks; the
slope of a track's frequency over time (>= 3 overs over >= 2 min) is its drift in Hz/min.
"""
from __future__ import annotations

import collections
import json
import sys

import numpy as np

STRATA = [(3, 6), (6, 10), (10, 20), (20, 99)]


def med(v, q=50):
    v = [x for x in v if x is not None]
    return f"{np.percentile(v, q):.2f}" if len(v) >= 5 else "-"


def share(v, pred):
    v = [x for x in v if x is not None]
    return f"{100 * np.mean([pred(x) for x in v]):.0f} %" if len(v) >= 5 else "-"


def gap_coh(rows, kind):
    n = sum(r["pairs"][kind][0] for r in rows)
    k = sum(r["pairs"][kind][1] for r in rows)
    return f"{100 * k / n:.0f} % ({n})" if n >= 20 else "-"


def tracks(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["piece"]].append(r)
    out = []
    for rs in by.values():
        rs.sort(key=lambda r: r["t"])
        used = [False] * len(rs)
        for i, r in enumerate(rs):
            if used[i]:
                continue
            tr, used[i] = [r], True
            for j in range(i + 1, len(rs)):
                if not used[j] and abs(rs[j]["hz"] - tr[-1]["hz"]) <= 25 and rs[j]["t"] - tr[-1]["t"] <= 600:
                    tr.append(rs[j]); used[j] = True
            if len(tr) >= 3 and tr[-1]["t"] - tr[0]["t"] >= 120:
                t = np.array([x["t"] for x in tr]) / 60.0
                f = np.array([x["hz"] for x in tr])
                out.append((np.polyfit(t, f, 1)[0], len(tr), t[-1] - t[0]))
    return out


def report(name, rows):
    rows = [r for r in rows if "snr500" in r]
    print(f"\n## {name}: {len(rows)} transmissions measured\n")
    print("| SNR500 dB | n | WPM p50 | dah/dit | CV dit | CV gap | coh 10 / 20 / 40 / 80 ms | element / letter / word gaps coherent "
          "| jitter Hz p50/p90 | |drift| Hz/s p90 | chirp |>5 Hz| |")
    print("|" + "---|" * 11)
    strata = []
    for lo, hi in STRATA:
        s = [r for r in rows if lo <= r["snr500"] < hi]
        strata.append(s)
        if not s:
            continue
        coh = " / ".join(med([r.get(f"coh{t}") for r in s]) for t in (10, 20, 40, 80))
        print(f"| {lo}-{hi if hi < 99 else ''} | {len(s)} | {med([r.get('wpm') for r in s])} | {med([r.get('dahdit') for r in s])} "
              f"| {med([r.get('cv_dit') for r in s])} | {med([r.get('cv_egap') for r in s])} | {coh} "
              f"| {gap_coh(s, 'element')} / {gap_coh(s, 'letter')} / {gap_coh(s, 'word')} "
              f"| {med([r.get('jitter_hz') for r in s])} / {med([r.get('jitter_hz') for r in s], 90)} "
              f"| {med([abs(r['drift_hz_s']) if r.get('drift_hz_s') is not None else None for r in s], 90)} "
              f"| {share([r.get('chirp_hz') for r in s], lambda x: abs(x) > 5)} |")
    # hard shares, each stratum weighted equally
    def eq(pred, key):
        vals = [np.mean([pred(r[key]) for r in s if r.get(key) is not None]) for s in strata
                if sum(r.get(key) is not None for r in s) >= 5]
        return f"{100 * np.mean(vals):.0f} %" if vals else "-"
    print(f"\nHard shares (strata weighted equally): coherence at 40 ms < 0.5: {eq(lambda x: x < 0.5, 'coh40')}; "
          f"at 80 ms < 0.5: {eq(lambda x: x < 0.5, 'coh80')}; dit CV > 0.3 (sloppy keying): {eq(lambda x: x > 0.3, 'cv_dit')}; "
          f"dah/dit < 2.5 or > 4: {eq(lambda x: x < 2.5 or x > 4, 'dahdit')}; jitter > 3 Hz: {eq(lambda x: x > 3, 'jitter_hz')}; "
          f"|drift| > 0.5 Hz/s: {eq(lambda x: abs(x) > 0.5, 'drift_hz_s')}; WPM >= 30: {eq(lambda x: x >= 30, 'wpm')}.")
    tr = tracks(rows)
    if tr:
        d = np.abs([x[0] for x in tr])
        print(f"\nLong-term drift ({len(tr)} tracks of >= 3 overs over >= 2 min, median span {np.median([x[2] for x in tr]):.1f} min): "
              f"|Hz/min| p50 {np.median(d):.2f}, p90 {np.percentile(d, 90):.2f}, max {d.max():.2f}; "
              f"> 1 Hz/min: {100 * np.mean(d > 1):.0f} %, > 5 Hz/min: {100 * np.mean(d > 5):.0f} %.")


def main():
    for p in sys.argv[1:]:
        report(p.rsplit("/", 1)[-1].replace(".jsonl", ""), [json.loads(l) for l in open(p)])


if __name__ == "__main__":
    main()
