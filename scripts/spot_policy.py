"""Spot policies for the blind contest replay, scored over several slices (OK1HRA's CQ WW IQ; local data only).

    python -I scripts/spot_policy.py runs/skimmer/v1_20m_1129 runs/skimmer/s2_* [--tune N]

Reads each replay's decodes.jsonl (joined text per transmission: the fair scoring, see skimmer_replay.py) and
summary.md (piece and slice), extracts call-shaped tokens per model and applies a grid of policies. Referees:
- CW Skimmer Server on the same receiver + RBN (as skimmer_replay: confirmed within +-1 kHz, +-5 min);
- the CQ WW CW 2026 public logs (scripts/cqww_index.py qso_2026.npz): a spot is ON AIR when its call is in a QSO
  line (either side) within +-1.5 kHz and +-3 min; that settles spots nobody spotted (a station answering a CQ);
- false = neither; bust = false and one edit from an on-air or confirmed call.
Recall = CW Skimmer's (call, kHz) in the slice found within +-1 kHz (as skimmer_replay).

Policy features (no 2026 data): transmissions the call was decoded in (start times >= 3 s apart) within +-1 kHz;
rival suppression (a one-edit variant decoded in more transmissions within +-1 kHz wins); the known-call list
(scp_2005_2025.tsv, a MASTER.SCP stand-in from earlier years' logs) lowering the transmissions a known call needs.
Selection rule (fixed before looking): the highest recall whose false spots per hour do not exceed the current
policy's (min_tx 2 + rivals); tuned on the first --tune slices, reported on the rest.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CQ = Path("/mnt/data/subnoise/derived/cqww")


def load_slice(d: Path):
    from ok1hra_spots import IQ, LOGS, meta, read_spots
    head = (d / "summary.md").read_text().splitlines()[0]
    m = re.search(r"replay: (\S+\.cf32), (\d+)-(\d+) s", head)
    piece, a, b = m.group(1), float(m.group(2)), float(m.group(3))
    mt = meta(IQ / (piece + ".meta"))
    T0, T1 = mt["start"] + a, mt["start"] + b
    lo, hi = (mt["center"] - 0.45 * mt["rate"]) / 1e3, (mt["center"] + 0.45 * mt["rate"]) / 1e3
    inband = lambda lst: [s for s in lst if lo <= s["khz"] <= hi]                  # noqa: E731
    skim = inband(read_spots(sorted(LOGS.glob("remote-*.log"))[0], T0 - 300, T1 + 300, "OK1HRA"))
    rbn = inband(read_spots(sorted(LOGS.glob("rbn-*.log"))[0], T0 - 300, T1 + 300))
    iono = inband(read_spots(sorted(LOGS.glob("local-*.log"))[0], T0, T1))
    recs = [json.loads(l) for l in open(d / "decodes.jsonl")]
    return dict(name=d.name, piece=piece, T0=T0, T1=T1, skim=skim, ref=skim + rbn, recs=recs,
                iono=[(s["call"], s["khz"] * 1e3, s["t"]) for s in iono])


class OnAir:
    """Calls in the 2026 QSO lines, sorted for a binary search."""

    def __init__(self):
        z = np.load(CQ / "qso_2026.npz", allow_pickle=False)
        calls = np.concatenate([z["own"], z["worked"]])
        t, khz = np.concatenate([z["t"], z["t"]]), np.concatenate([z["khz"], z["khz"]])
        o = np.argsort(calls, kind="stable")
        self.calls, self.t, self.khz = calls[o], t[o], khz[o]

    def __call__(self, call, khz, t):
        a, b = np.searchsorted(self.calls, call), np.searchsorted(self.calls, call, side="right")
        return a < b and bool(np.any((np.abs(self.khz[a:b] - khz) <= 1.5) & (np.abs(self.t[a:b] - t) <= 180)))


def known_calls(min_years: int, min_worked: int):
    out = set()
    for ln in open(CQ / "scp_2005_2025.tsv"):
        if ln.startswith("#"):
            continue
        c, y, w = ln.rstrip("\n").split("\t")
        if int(y) >= min_years or int(w) >= min_worked:
            out.add(c)
    return frozenset(out)


def raw_spots(sl, model):
    if model == "ionospotter (live)":
        return sl["iono"]
    from skimmer_replay import spots_of
    sp = []
    for r in sl["recs"]:
        h = r["hyp"].get(model)
        if h is not None:
            sp += spots_of(h, r["khz"] * 1e3, r["t0"])
    return sp


def one_edit(a: str, b: str) -> bool:
    """Edit distance exactly 1 (one substitution, insertion or deletion), in linear time."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or a == b:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] if la == lb else a[i:] == b[i + 1:]


class Prepared:
    """Per slice and model: every raw spot's transmission count, rival verdict and unique key, and every unique
    key's referee status (policy-independent), so that a policy is only a filter."""

    def __init__(self, sl, sp, onair):
        self.hours = (sl["T1"] - sl["T0"]) / 3600
        times = collections.defaultdict(set)
        for c, f, t in sp:
            times[(c, round(f / 1e3))].add(round(t / 3))
        ntx = {}

        def n_tx(c, kb):
            if (c, kb) not in ntx:
                ntx[(c, kb)] = len(set().union(*[times.get((c, kb + d), set()) for d in (-1, 0, 1)]))
            return ntx[(c, kb)]
        bucket = collections.defaultdict(set)
        for c, kb in times:
            bucket[kb].add(c)
        keys, rival, self.rows = {}, {}, []
        for c, f, t in sp:
            kb = round(f / 1e3)
            k = n_tx(c, kb)
            if (c, kb) not in rival:
                near = set().union(*[bucket.get(kb + d, set()) for d in (-1, 0, 1)])
                rival[(c, kb)] = any(one_edit(r, c) and n_tx(r, kb) > k for r in near)
                keys[(c, kb)] = (c, f / 1e3, t)
            self.rows.append((c, k, rival[(c, kb)], (c, kb)))
        ref = sl["ref"]
        good = {key: any(r["call"] == u[0] and abs(r["khz"] - u[1]) <= 1.0 for r in ref) or onair(*u)
                for key, u in keys.items()}
        goodc = {key[0] for key, g in good.items() if g} | {r["call"] for r in ref}
        self.status = {key: "good" if g else ("bust" if any(one_edit(key[0], c) for c in goodc) else "false")
                       for key, g in good.items()}
        skim_in = {(x["call"], round(x["khz"])) for x in sl["skim"] if sl["T0"] <= x["t"] <= sl["T1"]}
        self.nskim = len(skim_in)
        self.finds = {key: {k for k in skim_in if k[0] == u[0] and abs(u[1] - k[1]) <= 1.0} for key, u in keys.items()}

    def score(self, min_tx=1, min_tx_known=1, rivals=False, known=frozenset()):
        keys = {key for c, k, rw, key in self.rows
                if k >= (min_tx_known if c in known else min_tx) and not (rivals and rw)}
        st = collections.Counter(self.status[k] for k in keys)
        found = set().union(*[self.finds[k] for k in keys]) if keys else set()
        return collections.Counter(spots=len(keys), good=st["good"], false=st["false"] + st["bust"], bust=st["bust"],
                                   found=len(found), skim=self.nskim, hours=self.hours)


def total(rows):
    t = collections.Counter()
    for r in rows:
        t.update(r)
    return t


def fmt(t):
    return (f"recall {t['found']}/{t['skim']} ({100 * t['found'] / max(1, t['skim']):.0f} %), spots {t['spots']}, "
            f"on air {t['good']}, false {t['false']} ({t['false'] / max(1e-9, t['hours']):.0f}/h, busts "
            f"{t['bust']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--tune", type=int, default=0, help="slices (in the order given) to choose the policy on")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    slices = [load_slice(Path(d)) for d in a.dirs]
    onair = OnAir()
    models = a.models or sorted({m for sl in slices for r in sl["recs"][:1] for m in r["hyp"]})
    knowns = {"none": frozenset(), "logged": known_calls(1, 10**9), "logged|worked3": known_calls(1, 3),
              "worked1": known_calls(10**9, 1)}
    grid = [dict(min_tx=mt, min_tx_known=mk, rivals=rv, known=kn)
            for mt, mk, rv, kn in itertools.product((1, 2, 3), (1, 2), (False, True), knowns)
            if mk <= mt and (kn != "none" or mk == mt)]
    base = dict(min_tx=2, min_tx_known=2, rivals=True, known="none")
    raw1 = dict(min_tx=1, min_tx_known=1, rivals=False, known="none")
    tune, test = slices[:a.tune], slices[a.tune:]
    print(f"slices: tune {[s['name'] for s in tune]}, report {[s['name'] for s in test or slices]}")
    print("referees: CW Skimmer + RBN (+-1 kHz, +-5 min), CQ WW 2026 logs (+-1.5 kHz, +-3 min)\n")
    live = {s["name"]: Prepared(s, s["iono"], onair) for s in slices}
    print(f"## IonoSpotter live (e04 + its extractor), report slices: "
          f"{fmt(total(live[s['name']].score() for s in test or slices))}\n")
    for m in models:
        prep = {s["name"]: Prepared(s, raw_spots(s, m), onair) for s in slices}

        def run(p, sls):
            return total(prep[s["name"]].score(p["min_tx"], p["min_tx_known"], p["rivals"], knowns[p["known"]])
                         for s in sls)
        print(f"## {m}")
        print(f"- raw (every call-shaped token), report slices: {fmt(run(raw1, test or slices))}")
        best = base
        if tune:
            b = run(base, tune)
            lim = b["false"] / b["hours"]
            ok = [(r, p) for r, p in ((run(p, tune), p) for p in grid) if r["false"] / r["hours"] <= lim + 1e-9]
            best_r, best = max(ok, key=lambda rp: (rp[0]["found"], -rp[0]["false"]))
            print(f"- tune, current policy: {fmt(b)}")
            print(f"- tune, chosen {best}: {fmt(best_r)}")
        for name, p in (("current policy (2 tx + rivals)", base), (f"chosen {best}", best)):
            print(f"- report, {name}: {fmt(run(p, test or slices))}")
            for s in (test or slices):
                print(f"    {s['name']}: {fmt(run(p, [s]))}")
        print()


if __name__ == "__main__":
    main()
