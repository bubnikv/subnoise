"""Repeat combining on the synthetic band (runs/offair/combine_preregistered.txt): a call's evidence summed over a
station's repeats at the CTC posterior level. Per segment (a piece of one transmission between long blanks) the
probability that its CTC output contains the call (subnoise/contains_ctc.py), calibrated on the tuning half and
combined over the track's segments as a mixture likelihood ratio; spotted against threshold theta and rival margin mu.

    python -I scripts/combine.py pairs --runs runs/synth/post --truth /mnt/data/subnoise/derived/synthband
    python -I scripts/combine.py score --runs runs/synth/post --truth /mnt/data/subnoise/derived/synthband
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FPS = 3200 / 96
BLANK, SPACE = 41, 40
CUT_P, CUT_FR = 0.9, 50          # blank + space >= 0.9 for >= 1.5 s
LINK_KHZ, LINE_KHZ = 0.05, 0.15
MODELS = ("e04", "rc1")


def tuning(name: str) -> bool:
    return int(name[2:]) % 2 == 1


def segments(lp: np.ndarray):
    """lp [T, 42] -> [(a, b)] frame ranges between runs of >= CUT_FR frames with P(blank or space) >= CUT_P,
    cut at the middle of each run."""
    p = np.exp(lp.astype(np.float64))
    quiet = (p[:, BLANK] + p[:, SPACE]) >= CUT_P
    cuts, i, T = [], 0, len(quiet)
    while i < T:
        if quiet[i]:
            j = i
            while j < T and quiet[j]:
                j += 1
            if j - i >= CUT_FR:
                cuts.append((i + j) // 2)
            i = j
        else:
            i += 1
    edges = [0] + cuts + [T]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        am = lp[a:b].argmax(1)
        if b > a and np.any((am != BLANK) & (am != SPACE)):
            out.append((a, b))
    return out


def fold(lp: np.ndarray) -> np.ndarray:
    """Space folded into blank (the call is matched despaced, as spots_of)."""
    x = lp.astype(np.float64).copy()
    x[:, BLANK] = np.logaddexp(x[:, BLANK], x[:, SPACE])
    x[:, SPACE] = -1e4
    return x


def bound(lp_seg: np.ndarray) -> np.ndarray:
    """A certain space frame before and after the segment: its edges are word boundaries (--bounded)."""
    sp = np.full((1, lp_seg.shape[1]), -1e4)
    sp[0, SPACE] = 0.0
    return np.concatenate([sp, lp_seg.astype(np.float64), sp])


def contains_logp(lp_seg: np.ndarray, cands: list[str]) -> np.ndarray:
    """log P(the segment's CTC output contains c) for each candidate (c may hold spaces: ' OK1ABC ')."""
    import torch
    from subnoise.config import CHAR_TO_INDEX
    from subnoise.contains_ctc import contains_ctc_loss_fast
    x = torch.from_numpy(np.ascontiguousarray(np.broadcast_to(lp_seg, (len(cands),) + lp_seg.shape)))
    with torch.no_grad():
        loss = contains_ctc_loss_fast(x, [[CHAR_TO_INDEX[ch] for ch in c] for c in cands], reduction="none")
    return -loss.double().numpy()


def logit_from_logp(lpv: np.ndarray) -> np.ndarray:
    lpv = np.minimum(lpv, -1e-15)
    return np.clip(lpv - np.log(-np.expm1(lpv)), -30, 30)


def tracks_of(recs, model):
    idx = sorted((r["khz"], k) for k, r in enumerate(recs) if r["hyp"].get(model) is not None)
    out, cur = [], []
    for f, k in idx:
        if cur and f - cur[-1][0] > LINK_KHZ:
            out.append(cur)
            cur = []
        cur.append((f, k))
    if cur:
        out.append(cur)
    return [[k for _, k in tr] for tr in out]


def pairs(a):
    """Per piece and model: every (track, segment, candidate) with its contains-logit and truth labels -> JSON."""
    from skimmer_replay import spots_of
    runs, truth = Path(a.runs), Path(a.truth)
    for d in sorted(p for p in runs.iterdir() if (p / "posts.npz").exists()):
        out_f = d / (("pairs_b" if a.bounded else "pairs") + (f"_T{a.temp:g}" if a.temp != 1 else "") + ".json")
        if out_f.exists() and not a.force:
            continue
        tr = json.loads((truth / f"{d.name}.truth.json").read_text())
        T0 = tr["start"]
        st = [(s["call"], s["khz"], [(T0 + t0, T0 + t1, txt.replace(" ", "")) for t0, t1, txt in s["tx"]])
              for s in tr["stations"]]
        recs = [json.loads(l) for l in open(d / "decodes.jsonl")]
        posts = np.load(d / "posts.npz")
        res = {}
        for m in MODELS:
            rows, cands_out = [], []
            for ti, tk in enumerate(tracks_of(recs, m)):
                line = float(np.median([recs[k]["khz"] for k in tk]))
                cands = sorted({c for k in tk for c, _, _ in spots_of(recs[k]["hyp"][m], 0.0, 0.0)})
                if not cands:
                    continue
                near = [s for s in st if abs(s[1] - line) <= LINE_KHZ]
                for c in cands:
                    cands_out.append(dict(track=ti, line=line, c=c, true=any(s[0] == c for s in near)))
                for k in tk:
                    key = f"{m}__{k}"
                    if key not in posts.files:
                        continue
                    lp = posts[key]
                    if a.temp != 1:            # frame temperature: softer posteriors, a near miss earns some credit
                        z = lp.astype(np.float64) / a.temp
                        lp = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
                    x = None if a.bounded else fold(lp)
                    for si, (fa, fb) in enumerate(segments(lp)):
                        ta, tb = recs[k]["t0"] + fa / FPS, recs[k]["t0"] + fb / FPS
                        if a.bounded:      # the call as a whole word: ' c ' (fragments of a call earn nothing)
                            lg = logit_from_logp(contains_logp(bound(lp[fa:fb]), [f" {c} " for c in cands]))
                        else:
                            lg = logit_from_logp(contains_logp(x[fa:fb], cands))
                        for c, v in zip(cands, lg):
                            lab = any(s[0] == c and any(t0 < tb and t1 > ta and c in txt for t0, t1, txt in s[2])
                                      for s in near)
                            rows.append(dict(track=ti, rec=k, seg=si, ta=ta, tb=tb, c=c, x=float(v), y=lab))
            res[m] = dict(rows=rows, cands=cands_out)
        tmp = out_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(out_f)
        print(f"{d.name}: " + ", ".join(f"{m} {len(res[m]['cands'])} candidates {len(res[m]['rows'])} pairs"
                                        for m in MODELS), flush=True)


def fit_logistic(x: np.ndarray, y: np.ndarray, iters: int = 50):
    """logit q = a x + b by Newton's method (with a tiny ridge)."""
    w = np.zeros(2)
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(iters):
        z = np.clip(X @ w, -35, 35)
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + 1e-6 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])


def evidence(pc, cal):
    """{(track, c): S} for one piece/model."""
    a, b, pi, rho, prior = cal["a"], cal["b"], cal["pi"], cal["rho"], cal["prior"]
    lo_pi = math.log(pi / (1 - pi))
    S = {(c["track"], c["c"]): math.log(prior / (1 - prior)) for c in pc["cands"]}
    for r in pc["rows"]:
        lq = a * r["x"] + b                                   # calibrated log-odds that the segment contains c
        lr = rho * math.exp(min(60.0, lq - lo_pi)) + (1 - rho)
        S[(r["track"], r["c"])] += math.log(lr)
    return S


def rivals_ok(S, mu):
    """{(track, c): passes the margin against every rival on its track}."""
    from spot_policy import one_edit
    by_tr = collections.defaultdict(list)
    for (t, c), v in S.items():
        by_tr[t].append((c, v))
    ok = {}
    for t, lst in by_tr.items():
        for c, v in lst:
            ok[(t, c)] = all(v - w >= mu for r, w in lst if r != c and (one_edit(r, c) or c in r))
    return ok


def spots(S, ok, lines, theta):
    """Spots (c, kHz): passing theta and margin; the same call within +-1 kHz once (the strongest)."""
    keep = []
    for (t, c), v in sorted(S.items(), key=lambda kv: -kv[1]):
        if v < theta or not ok[(t, c)]:
            continue
        f = lines[t]
        if any(c == c2 and abs(f - f2) <= 1.0 for c2, f2 in keep):
            continue
        keep.append((c, f))
    return keep


def judge(sp, stations):
    """-> (found station indices, false, busts) as synth_band score."""
    from spot_policy import one_edit
    found, fa, bu = set(), 0, 0
    for c, f in sp:
        for i, s in enumerate(stations):
            if s["call"] == c and abs(f - s["khz"]) <= 1.0:
                found.add(i)
        near = [s["call"] for s in stations if abs(s["khz"] - f) <= 1.0]
        if c in near:
            continue
        if any(one_edit(c, x) for x in near):
            bu += 1
        else:
            fa += 1
    return found, fa, bu


def s50(rows, key):
    """SNR (dB) at 50 % found, 2 dB bins -12..20, linear interpolation (as synth_band score)."""
    curve = []
    for lo in range(-12, 20, 2):
        b = [r for r in rows if lo <= r["snr"] < lo + 2]
        if b:
            curve.append((lo + 1, sum(r[key] for r in b) / len(b)))
    for i in range(1, len(curve)):
        if curve[i - 1][1] < 0.5 <= curve[i][1]:
            (x0, y0), (x1, y1) = curve[i - 1], curve[i]
            return x0 + (0.5 - y0) / (y1 - y0) * (x1 - x0)
    return float("nan")


def score(a):
    from role_score import sign_p
    from synth_band import policy_keys
    runs, truth = Path(a.runs), Path(a.truth)
    pieces = sorted(p for p in runs.iterdir() if (p / a.pairs).exists())
    data = {}
    for d in pieces:
        tr = json.loads((truth / f"{d.name}.truth.json").read_text())
        recs = [json.loads(l) for l in open(d / "decodes.jsonl")]
        data[d.name] = (tr, recs, json.loads((d / a.pairs).read_text()))
    tune = [n for n in data if tuning(n)]
    test = [] if a.tuning_only else [n for n in data if not tuning(n)]
    data = {n: data[n] for n in tune + test}
    print(f"## repeat combining: {len(tune)} tuning pieces, {len(test)} test pieces ({runs})\n")
    out = {}
    base = {}                     # (model, point, piece) -> spots
    for n, (tr, recs, _) in data.items():
        for m in MODELS:
            for point, timed in (("current", False), ("timed", True)):
                base[(m, point, n)] = policy_keys(recs, m, timed=timed)
    for m in MODELS:
        # calibration on the tuning half
        xs = np.array([r["x"] for n in tune for r in data[n][2][m]["rows"]])
        ys = np.array([r["y"] for n in tune for r in data[n][2][m]["rows"]], float)
        ca, cb = fit_logistic(xs, ys)
        true_c = {(n, c["track"], c["c"]) for n in tune for c in data[n][2][m]["cands"] if c["true"]}
        seg_true = [r["y"] for n in tune for r in data[n][2][m]["rows"] if (n, r["track"], r["c"]) in true_c]
        cal = dict(a=ca, b=cb, pi=float(ys.mean()), rho=float(np.mean(seg_true)),
                   prior=float(np.mean([c["true"] for n in tune for c in data[n][2][m]["cands"]])))
        ev = {}
        for n, (tr, recs, pc) in data.items():
            S = evidence(pc[m], cal)
            lines = {c["track"]: c["line"] for c in pc[m]["cands"]}
            ev[n] = (S, lines)
        hours_t = sum(data[n][0]["dur"] for n in tune) / 3600
        bad_timed = sum(sum(judge(base[(m, "timed", n)], data[n][0]["stations"])[1:]) for n in tune) / hours_t
        allS = np.array(sorted({v for n in tune for v in ev[n][0].values()}))
        grid = np.unique(np.quantile(allS, np.linspace(0, 1, 600)))
        best = None
        for mu in (0.0, 1.0, 2.0, 4.0):
            oks = {n: rivals_ok(ev[n][0], mu) for n in data}
            for th in grid:
                nf, bad = 0, 0
                for n in tune:
                    f, fa, bu = judge(spots(ev[n][0], oks[n], ev[n][1], th), data[n][0]["stations"])
                    nf += len(f)
                    bad += fa + bu
                if bad / hours_t <= bad_timed and (best is None or nf > best[0] or (nf == best[0] and th > best[2])):
                    best = (nf, mu, float(th), bad / hours_t)
        cal.update(mu=best[1], theta=best[2], tune_found=best[0], tune_bad_h=best[3], timed_bad_h=bad_timed)
        print(f"- {m}: calibration a {ca:.3f} b {cb:.3f}, pi {cal['pi']:.3f}, rho {cal['rho']:.3f}, prior "
              f"{cal['prior']:.3f}; operating point mu {best[1]:g}, theta {best[2]:.2f}: tuning found {best[0]}, bad / h "
              f"{best[3]:.0f} (timed {bad_timed:.0f})")
        oks = {n: rivals_ok(ev[n][0], cal["mu"]) for n in data}
        for n in data:
            base[(m, "combined", n)] = spots(ev[n][0], oks[n], ev[n][1], cal["theta"])
        out[m] = cal
    print()
    points = ("current", "timed", "combined")
    for lab, names in (("test half, pooled (S1 + S2)", test), ("test half, S1 (sb)", [n for n in test if n[:2] == "sb"]),
                       ("test half, S2 (sl, low band)", [n for n in test if n[:2] == "sl"]),
                       ("tuning half, pooled (fitted here)", tune)):
        if not names:
            continue
        rows = []
        bad = collections.Counter()
        hours = sum(data[n][0]["dur"] for n in names) / 3600
        for n in names:
            stations = data[n][0]["stations"]
            res = {}
            for m in MODELS:
                for p in points:
                    f, fa, bu = judge(base[(m, p, n)], stations)
                    res[(m, p)] = f
                    bad[(m, p, "false")] += fa
                    bad[(m, p, "bust")] += bu
            for i, s in enumerate(stations):
                rows.append(dict(snr=s["snr"], fading=s["fading"],
                                 **{f"{m}/{p}": i in res[(m, p)] for m in MODELS for p in points}))
        print(f"### {lab}: {len(names)} pieces, {len(rows)} stations, {hours:.2f} h\n")
        cols = [f"{m}/{p}" for m in MODELS for p in points]
        print("| SNR500 dB | stations | " + " | ".join(cols) + " |")
        print("|---|---|" + "---|" * len(cols))
        for lo in range(-12, 20, 2):
            b = [r for r in rows if lo <= r["snr"] < lo + 2]
            if b and lo < 4:
                print(f"| {lo}..{lo + 2} | {len(b)} | " + " | ".join(f"{100 * sum(r[c] for r in b) / len(b):.0f} %"
                                                                  for c in cols) + " |")
        print()
        print("| model | point | found | SNR at 50 % found | false / h | busts / h | bad / h |")
        print("|---|---|---|---|---|---|---|")
        for m in MODELS:
            for p in points:
                fa, bu = bad[(m, p, "false")] / hours, bad[(m, p, "bust")] / hours
                print(f"| {m} | {p} | {sum(r[f'{m}/{p}'] for r in rows)} / {len(rows)} | {s50(rows, f'{m}/{p}'):+.1f} dB"
                      f" | {fa:.0f} | {bu:.0f} | {fa + bu:.0f} |")
        print()
        for x, y in [(f"{m}/combined", f"{m}/timed") for m in MODELS] + [(f"rc1/{p}", f"e04/{p}") for p in points]:
            ox = sum(r[x] and not r[y] for r in rows)
            oy = sum(r[y] and not r[x] for r in rows)
            print(f"- {x} vs {y}: found only by the first {ox}, only by the second {oy} (p = {sign_p(ox, oy):.3g})")
        print()
    (runs / a.fit_out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--runs", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--bounded", action="store_true", help="score ' call ' (a whole word) -> pairs_b.json")
    p.add_argument("--temp", type=float, default=1.0, help="frame temperature (log-probs / T, renormalised)")
    s = sub.add_parser("score")
    s.add_argument("--runs", required=True)
    s.add_argument("--truth", required=True)
    s.add_argument("--pairs", default="pairs.json")
    s.add_argument("--tuning-only", action="store_true", help="fit and report the tuning half only (test unseen)")
    s.add_argument("--fit-out", default="combine_fit.json")
    a = ap.parse_args()
    pairs(a) if a.cmd == "pairs" else score(a)


if __name__ == "__main__":
    main()
