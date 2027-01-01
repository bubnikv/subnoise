"""Log-based contest referee (runs/skimmer/logref_preregistered.txt): stations the CQ WW logs show running (>= 3
distinct loggers at the same frequency within the slice +-2 min), gated by the replay's detector, and the share each
model's spot policy spots.

    python -I scripts/logref_score.py --sets rc1m,rc1m4 --models rc1 e04 --sign rc1 e04
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"


def log_runners(z, T0, T1, fmin, fmax, min_loggers=3, tol=0.5, pad=120):
    """[(call, kHz)] of stations >= min_loggers distinct loggers logged within tol kHz of their median kHz."""
    sel = (z["t"] >= T0 - pad) & (z["t"] <= T1 + pad) & (z["khz"] >= fmin) & (z["khz"] <= fmax)
    by = collections.defaultdict(list)
    for w, o, k in zip(z["worked"][sel], z["own"][sel], z["khz"][sel]):
        by[str(w)].append((float(k), str(o)))
    out = []
    for call, v in by.items():
        ks = sorted(k for k, _ in v)
        used = set()
        for i, k0 in enumerate(ks):                      # clusters: each frequency the station was logged on
            if i in used:
                continue
            grp = [j for j, k in enumerate(ks) if abs(k - k0) <= tol]
            med = float(np.median([ks[j] for j in grp]))
            loggers = {o for k, o in v if abs(k - med) <= tol}
            used |= set(grp)
            if len(loggers) >= min_loggers and not any(c == call and abs(f - med) <= 1.0 for c, f in out):
                out.append((call, med))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--models", nargs="+", default=["rc1", "e04"])
    ap.add_argument("--sign", nargs=2, action="append", default=[], metavar=("A", "B"))
    a = ap.parse_args()
    import spot_policy as sp
    from dict_policy import DICTS, home_call, load_scp
    from policy_timed import raw_timed
    from role_score import sign_p
    tier_a = load_scp(DICTS / "master_scp/MASTER.SCP")
    tier_b = load_scp(DICTS / "clublog_scp/clublog.scp.gz") - tier_a
    z = np.load(sp.CQ / "qso_2026.npz", allow_pickle=False)
    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    found = collections.defaultdict(set)
    nrun = 0
    for d in dirs:
        sl = sp.load_slice(d)
        khz = [r["khz"] for r in sl["recs"]]
        if not khz:
            continue
        runners = log_runners(z, sl["T0"], sl["T1"], min(khz) - 1, max(khz) + 1)
        gated = [(c, f) for c, f in runners if any(abs(r["khz"] - f) <= 0.15 and r["t1"] >= sl["T0"] and r["t0"] <= sl["T1"]
                                                   for r in sl["recs"])]
        keys = {(d.name, c, round(f, 1)) for c, f in gated}
        nrun += len(keys)
        skim = [(x["call"], x["khz"]) for x in sl["skim"] if sl["T0"] <= x["t"] <= sl["T1"]]
        found["CW Skimmer"] |= {k for k in keys if any(c == k[1] and abs(f - k[2]) <= 1.0 for c, f in skim)}
        for m in a.models:
            if m not in sl["recs"][0]["hyp"]:
                continue
            raw = raw_timed(sl, m)
            p = sp.Prepared(sl, raw, onair)
            freqs = collections.defaultdict(list)                  # a spot key's frequency: the median of its reads
            for c, f, t in raw:
                freqs[(c, round(f / 1e3))].append(f / 1e3)

            def tier(c):
                h = home_call(c)
                return 0 if h in tier_a else 1 if h in tier_b else 2
            for name, need in (("P0", (2, 2, 2)), ("P1", (2, 2, 3))):
                spots = {key for c, k, rw, key in p.rows if not rw and k >= need[tier(c)]}
                sp_list = [(key[0], float(np.median(freqs[key]))) for key in spots]
                found[(m, name)] |= {k for k in keys if any(c == k[1] and abs(kb - k[2]) <= 1.0 for c, kb in sp_list)}
    print(f"## {a.sets}: {len(dirs)} slices, {nrun} log runners (>= 3 loggers, detector-gated)\n")
    print("| decoder | point | log recall |")
    print("|---|---|---|")
    print(f"| CW Skimmer (referee) | its own | {len(found['CW Skimmer'])}/{nrun} ({100 * len(found['CW Skimmer']) / max(1, nrun):.1f} %) |")
    for m in a.models:
        for name in ("P0", "P1"):
            f = found[(m, name)]
            print(f"| {m} | {name} | {len(f)}/{nrun} ({100 * len(f) / max(1, nrun):.1f} %) |")
    print()
    for x, y in a.sign:
        for name in ("P0", "P1"):
            fx, fy = found[(x, name)], found[(y, name)]
            ox, oy = len(fx - fy), len(fy - fx)
            print(f"- {name}: {x} vs {y}: only {x} {ox}, only {y} {oy} (p = {sign_p(ox, oy):.2g})")


if __name__ == "__main__":
    main()
