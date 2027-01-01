"""Call dictionaries in the replay's spot policy (runs/skimmer/dict_policy_preregistered.txt): re-scores existing replay
decodes with read counts by dictionary tier. Tier A = MASTER.SCP, B = Club Log SCP minus A, U = neither (a portable
form by its home call); P3 also drops calls whose prefix cty.dat does not know.

    python -I scripts/dict_policy.py --sets rc1m,rc1m4 --models rc1 e04
    python -I scripts/dict_policy.py --sets o1m,o2 --models rc1 e04

The dictionaries live in /mnt/data/subnoise/dicts (ABOUT.md there; local only).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
SK = ROOT / "runs" / "skimmer"
DICTS = Path("/mnt/data/subnoise/dicts")

# min reads per tier (A, B, U)
POLICIES = {"P0": (2, 2, 2), "P1": (2, 2, 3), "P2": (1, 2, 3), "P3": (2, 2, 3)}
# --roles (D): R1 = P1; RH = R1 and holder evidence; RK = R1 + known (A/B) once-read holders; RHK = RH + RK's extra
ROLE_POLICIES = ("R1", "RH", "RK", "RHK")


def home_call(c: str) -> str:
    """A portable form's home call: the longest '/'-separated part holding a digit (else the whole)."""
    parts = [p for p in c.split("/") if any(ch.isdigit() for ch in p)]
    return max(parts, key=len) if parts else c


def load_scp(path: Path) -> set[str]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", errors="replace") as f:
        return {l.strip().upper() for l in f if l.strip() and l[0] not in "#!"}


def load_cty(path: Path):
    """cty.dat -> (prefixes, exact calls). Each entity's alias list: comma-separated, ';' ends it, '=' marks an exact
    call, (cq) [itu] <lat/lon> {cont} ~tz~ are overrides (dropped)."""
    text = path.read_text(errors="replace")
    prefixes, exact = set(), set()
    for block in text.split(";"):
        if ":" not in block:
            continue
        aliases = block.rsplit(":", 1)[1]
        for a in aliases.replace("\n", " ").split(","):
            a = re.sub(r"\(.*?\)|\[.*?\]|<.*?>|\{.*?\}|~.*?~", "", a).strip().upper()
            if not a:
                continue
            (exact if a.startswith("=") else prefixes).add(a.lstrip("="))
    return prefixes, exact


def cty_known(c: str, prefixes, exact) -> bool:
    if c in exact:
        return True
    parts = [c] + c.split("/")
    return any(p[:n] in prefixes for p in parts for n in range(len(p), 0, -1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--clean", type=int, default=0, help="off-contest referee cleaned by RBN consensus (scripts/rbn_clean.py)")
    ap.add_argument("--models", nargs="+", default=["rc1", "e04"])
    ap.add_argument("--dicts", default=str(DICTS))
    ap.add_argument("--roles", action="store_true", help="D: the tiers with role evidence (R1, RH, RK, RHK)")
    a = ap.parse_args()
    import spot_policy as sp
    sp.CLEAN = a.clean
    from eval_offair import norm
    from policy_timed import raw_timed
    from role_score import roles_v2
    D = Path(a.dicts)
    tier_a = load_scp(D / "master_scp/MASTER.SCP")
    tier_b = load_scp(D / "clublog_scp/clublog.scp.gz") - tier_a
    prefixes, exact = load_cty(D / "cty/cty.dat")

    def tier(c):
        h = home_call(c)
        return 0 if h in tier_a else 1 if h in tier_b else 2

    dirs = sorted(d for s in a.sets.split(",") for d in SK.glob(f"{s}_*") if d.is_dir() and (d / "decodes.jsonl").exists())
    onair = sp.OnAir()
    tot = collections.defaultdict(collections.Counter)
    found = collections.defaultdict(set)
    tiers_seen = collections.defaultdict(collections.Counter)
    hours, nskim = 0.0, 0
    for d in dirs:
        sl = sp.load_slice(d)
        hours += (sl["T1"] - sl["T0"]) / 3600
        first = True
        for m in a.models:
            if m not in sl["recs"][0]["hyp"]:
                continue
            p = sp.Prepared(sl, raw_timed(sl, m), onair)
            if first:
                nskim += p.nskim
                first = False
            if a.roles:
                ev = {}
                for c, k, rw, key in p.rows:
                    if key in ev or rw:
                        continue
                    h = cc = 0
                    for r in sl["recs"]:
                        t = r["hyp"].get(m)
                        if t and abs(r["khz"] - key[1]) <= 1.0 and key[0] in t.replace(" ", ""):
                            hh, c2 = roles_v2(t, key[0])          # as role_score.py (raw text)
                            h += hh
                            cc += c2
                    ev[key] = h >= 1 and h >= 2 * cc
            for name in (ROLE_POLICIES if a.roles else POLICIES):
                keys = set()
                for c, k, rw, key in p.rows:
                    if rw:
                        continue
                    if a.roles:
                        base_ok = k >= (2, 2, 3)[tier(c)]
                        once_ok = k >= 1 and tier(c) < 2 and ev[key]
                        ok = {"R1": base_ok, "RH": base_ok and ev[key], "RK": base_ok or once_ok,
                              "RHK": (base_ok and ev[key]) or once_ok}[name]
                        if ok:
                            keys.add(key)
                        continue
                    need = POLICIES[name]
                    if name == "P3" and not cty_known(c, prefixes, exact):
                        continue
                    if k >= need[tier(c)]:
                        keys.add(key)
                t = tot[(m, name)]
                t["spots"] += len(keys)
                t["good"] += sum(p.status[k] == "good" for k in keys)
                t["false"] += sum(p.status[k] == "false" for k in keys)
                t["bust"] += sum(p.status[k] == "bust" for k in keys)
                found[(m, name)] |= {(d.name, *f) for k in keys for f in p.finds[k]}
                if name in ("P0", "R1"):
                    for k in keys:
                        tiers_seen[(m, p.status[k])][tier(k[0])] += 1
    print(f"## {a.sets}: {len(dirs)} slices, {hours:.2f} h, {nskim} referee calls; tiers A = MASTER.SCP {len(tier_a)}, "
          f"B = Club Log only {len(tier_b)}\n")
    print("| model | policy | reads A/B/U | recall | spots | confirmed | false / h | busts / h | false+bust / h |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in a.models:
        for name in (ROLE_POLICIES if a.roles else POLICIES):
            need = POLICIES.get(name, (2, 2, 3))
            t = tot[(m, name)]
            fb = (t["false"] + t["bust"]) / hours
            print(f"| {m} | {name} | {'/'.join(map(str, need))}{' +cty' if name == 'P3' else ''} | "
                  f"{len(found[(m, name)])}/{nskim} ({100 * len(found[(m, name)]) / max(1, nskim):.1f} %) | {t['spots']} | "
                  f"{t['good']} | {t['false'] / hours:.1f} | {t['bust'] / hours:.1f} | {fb:.1f} |")
    print(f"\n{'R1' if a.roles else 'P0'} spots by referee status and tier (A / B / U):\n")
    for m in a.models:
        print(f"- {m}: " + "; ".join(f"{s} {tiers_seen[(m, s)][0]} / {tiers_seen[(m, s)][1]} / {tiers_seen[(m, s)][2]}"
                                     for s in ("good", "bust", "false")))


if __name__ == "__main__":
    main()
