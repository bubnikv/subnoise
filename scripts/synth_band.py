"""Synthetic band test with known truth (runs/offair/callfind_preregistered.txt B): multi-station 96 kHz IQ pieces whose
every call is known, replayed by the unchanged skimmer pipeline (scripts/skimmer_replay.py --no-refs: detector, line
refinement, rendering, decoders, spots) and scored here with the replay's spot policy.

    python -I scripts/synth_band.py make --seeds 1-12 --out /mnt/data/subnoise/derived/synthband
    python -I scripts/synth_band.py make --seeds 100 --stations 0 --out /mnt/data/subnoise/derived/synthband   # noise
    python -I scripts/skimmer_replay.py --no-refs --piece /mnt/data/subnoise/derived/synthband/sb01.cf32 --t0 0 \
        --dur 300 --models ... --out runs/synth/v1/sb01 [--detector v2]
    python -I scripts/synth_band.py score --truth /mnt/data/subnoise/derived/synthband --runs runs/synth/v1

Pieces: AWGN of unit power per complex sample; stations >= 400 Hz apart in +-40 kHz; SNR500 = key-down power against
the noise in 500 Hz (the bench's units); machine keying; half static, half Rayleigh flat fading; runner traffic.
Built in the frequency domain: each station's 2 kHz complex baseband (envelope x fading) is placed into the slice's
spectrum at its offset (same 1/dur Hz grid), one inverse FFT, then the noise.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
FS, FS_LOW = 96000, 2000
CENTER = 14_050_000.0
SCP = Path("/mnt/data/subnoise/derived/cqww/scp_2005_2025.tsv")


def seeds_of(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def call_list() -> list[str]:
    import re
    ok = re.compile(r"^[A-Z0-9]{1,3}[0-9][A-Z0-9]*[A-Z]$")
    out = []
    for ln in open(SCP):
        if ln.startswith("#"):
            continue
        c, y, _ = ln.rstrip("\n").split("\t")
        if int(y) >= 2 and "/" not in c and 3 <= len(c) <= 7 and ok.match(c) and any(ch.isdigit() for ch in c):
            out.append(c)
    return sorted(out)


def machine_style(rng, wpm):
    from subnoise.sim.morse import KeyerStyle
    return KeyerStyle(wpm=wpm, keyer="paddle", jitter=rng.uniform(0.0, 0.02), weight=rng.uniform(2.9, 3.3),
                      char_gap=rng.uniform(2.8, 3.4), word_gap=rng.uniform(6.0, 8.0), rise_ms=rng.uniform(3.0, 6.0))


def messages(rng, c: str) -> str:
    nr = int(rng.integers(1, 41))
    return str(rng.choice([f"CQ TEST {c}", f"{c} TEST", f"CQ {c} {c} TEST", f"TU {c}", f"TU {c} TEST", f"5NN {nr}",
                           f"CQ CQ DE {c} {c} K"]))


def make_piece(seed: int, n_st: int, dur: float, calls: list[str], out: Path, lowband: bool = False):
    """lowband (callfind_preregistered.txt E): stations >= 120 Hz apart, half of them 120-300 Hz from an earlier one
    (QRM), lightning crashes (1 per s, a piece level 15-30 dB over the noise) and crackle (p 1e-3, 15 dB)."""
    from subnoise.sim.channel import gaussian_doppler_process
    from subnoise.sim.morse import key_text
    rng = np.random.default_rng(seed)
    N, M = int(dur * FS), int(dur * FS_LOW)
    Y = np.zeros(N, np.complex128)
    freqs: list[float] = []
    sep = 120 if lowband else 400
    while len(freqs) < n_st:
        if lowband and freqs and rng.random() < 0.5:
            f = freqs[int(rng.integers(len(freqs)))] + float(rng.choice([-1, 1]) * rng.uniform(120, 300))
            if abs(f) > 40000:
                continue
        else:
            f = float(rng.uniform(-40000, 40000))
        if all(abs(f - g) >= sep for g in freqs):
            freqs.append(f)
    picks = rng.choice(len(calls), size=n_st, replace=False) if n_st else []
    fk = np.fft.fftfreq(M, 1 / FS_LOW)
    stations = []
    for i in range(n_st):
        c = calls[int(picks[i])]
        snr = float(rng.uniform(-12, 20))
        wpm = float(rng.uniform(18, 36))
        fading = bool(rng.random() < 0.5)
        spread = float(rng.uniform(0.1, 1.0)) if fading else 0.0
        st = machine_style(rng, wpm)
        env = np.zeros(M, np.float32)
        t = float(rng.uniform(0, 10))
        txs = []
        while t < dur - 1.0:
            msg = messages(rng, c)
            k = key_text(msg, st, FS_LOW, rng)
            a = int(t * FS_LOW)
            b = min(M, a + len(k.envelope))
            env[a:b] = np.maximum(env[a:b], k.envelope[:b - a])
            t1 = t + len(k.envelope) / FS_LOW
            txs.append((round(t, 3), round(min(t1, dur), 3), msg))
            t = t1 + float(rng.uniform(3, 12))
        amp = np.sqrt(10 ** (snr / 10) * 500.0 / FS)       # key-down power vs unit noise density x 500 Hz
        g = gaussian_doppler_process(M, FS_LOW, spread, rng) if fading else np.ones(M, np.complex64)
        S = np.fft.fft(amp * env * g)
        idx = np.round((freqs[i] + fk) * dur).astype(np.int64) % N
        Y[idx] += S * (N / M)
        stations.append(dict(call=c, khz=(CENTER + freqs[i]) / 1e3, snr=round(snr, 2), wpm=round(wpm, 1),
                             fading=fading, spread=round(spread, 2), tx=txs))
    x = np.fft.ifft(Y).astype(np.complex64)
    del Y
    x += ((rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)).astype(np.complex64)
    qrn_db = None
    if lowband:
        from subnoise.sim.noise import crackle, qrn_crashes
        qrn_db = float(rng.uniform(15, 30))
        q = qrn_crashes(2, N, FS, rng, rate_hz=1.0, level_db=qrn_db, correlation=0.0) / np.sqrt(2)
        x += (q[0] + 1j * q[1]).astype(np.complex64)
        del q
        c = crackle(2, N, rng, prob=1e-3, level_db=15.0) / np.sqrt(2)
        x += (c[0] + 1j * c[1]).astype(np.complex64)
        del c
    name = (f"sl{seed:02d}" if lowband else f"sb{seed:02d}") if n_st else f"sbnoise{seed}"
    x.tofile(out / f"{name}.cf32")
    start = 1_800_000_000.0 + seed * 1000
    (out / f"{name}.cf32.meta").write_text(f"file: {name}.cf32 (synthetic, scripts/synth_band.py seed {seed})\n"
                                          f"start_unix: {start}\ncenter_hz: {CENTER:.0f}\nrate_hz: {FS}\nframes: {N}\n"
                                          f"duration_s: {dur}\n---\n")
    (out / f"{name}.truth.json").write_text(json.dumps(dict(seed=seed, start=start, dur=dur, lowband=lowband,
                                                            qrn_db=qrn_db, stations=stations), indent=1))
    print(f"{name}: {n_st} stations, {sum(len(s['tx']) for s in stations)} transmissions", flush=True)


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def policy_keys(recs, model, timed=False):
    """The replay's spot policy (spot_policy.Prepared): (call, kHz of the first spot) for calls spotted in >= 2
    transmissions (start times >= 3 s apart) within +-1 kHz and not a one-edit variant of a call spotted more there.
    timed: each read dated inside its transmission (policy_timed.spots_timed)."""
    from skimmer_replay import spots_of
    from spot_policy import one_edit
    from policy_timed import spots_timed
    sp = []
    for r in recs:
        h = r["hyp"].get(model)
        if h:
            sp += spots_timed(h, r["khz"] * 1e3, r["t0"], r["t1"]) if timed else spots_of(h, r["khz"] * 1e3, r["t0"])
    times = collections.defaultdict(set)
    first = {}
    for c, f, t in sp:
        kb = round(f / 1e3)
        times[(c, kb)].add(round(t / 3))
        first.setdefault((c, kb), f / 1e3)
    ntx = lambda c, kb: len(set().union(*[times.get((c, kb + d), set()) for d in (-1, 0, 1)]))  # noqa: E731
    bucket = collections.defaultdict(set)
    for c, kb in times:
        bucket[kb].add(c)
    out = []
    for (c, kb), f in first.items():
        k = ntx(c, kb)
        if k < 2:
            continue
        near = set().union(*[bucket.get(kb + d, set()) for d in (-1, 0, 1)])
        if any(one_edit(r, c) and ntx(r, kb) > k for r in near):
            continue
        out.append((c, f))
    return out


def score(a):
    from spot_policy import one_edit
    runs = Path(a.runs)
    pieces = sorted(d for d in runs.iterdir() if (d / "decodes.jsonl").exists())
    models = None
    st_rows = []                 # per station: snr, fading, {model: found}, det, {model: read}
    fals = collections.Counter()
    bust = collections.Counter()
    hours = 0.0
    ntx = 0
    for d in pieces:
        tr = json.loads((Path(a.truth) / f"{d.name}.truth.json").read_text())
        recs = [json.loads(l) for l in open(d / "decodes.jsonl")]
        ntx += len(recs)
        T0 = tr["start"]
        hours += tr["dur"] / 3600
        ms = sorted({m for r in recs for m in r["hyp"]}) if recs else []
        models = ms if models is None else [m for m in models if m in ms] or models
        stations = tr["stations"]
        pk = {m: policy_keys(recs, m) for m in ms}
        for s in stations:
            spans = [(T0 + t0, T0 + t1) for t0, t1, _ in s["tx"]]
            near = [r for r in recs if abs(r["khz"] - s["khz"]) <= 0.15
                    and any(r["t0"] <= b and r["t1"] >= a_ for a_, b in spans)]
            row = dict(snr=s["snr"], fading=s["fading"], det=bool(near),
                       found={m: any(c == s["call"] and abs(f - s["khz"]) <= 1.0 for c, f in pk[m]) for m in ms},
                       read={m: any(s["call"] in (r["hyp"].get(m) or "").replace(" ", "") for r in near) for m in ms})
            st_rows.append(row)
        for m in ms:
            for c, f in pk[m]:
                calls_near = [s["call"] for s in stations if abs(s["khz"] - f) <= 1.0]
                if c in calls_near:
                    continue
                if any(one_edit(c, x) for x in calls_near):
                    bust[m] += 1
                else:
                    fals[m] += 1
    if not st_rows and not pieces:
        raise SystemExit("no decodes")
    print(f"## {runs}: {len(pieces)} pieces, {len(st_rows)} stations, {ntx} transmissions decoded, {hours:.2f} h\n")
    edges = list(range(-12, 21, 2))
    for split, sel in (("all", lambda r: True), ("static", lambda r: not r["fading"]), ("fading", lambda r: r["fading"])):
        rows = [r for r in st_rows if sel(r)]
        if not rows:
            continue
        print(f"### found (policy spot of the exact call within 1 kHz), {split} ({len(rows)} stations)\n")
        print("| SNR500 dB | stations | detected | " + " | ".join(f"{m} found | {m} read" for m in models) + " |")
        print("|---|---|---|" + "---|---|" * len(models))
        curve = {m: [] for m in models}
        for lo in edges[:-1]:
            b = [r for r in rows if lo <= r["snr"] < lo + 2]
            if not b:
                continue
            n = len(b)
            cells = []
            for m in models:
                fr = sum(r["found"].get(m, False) for r in b) / n
                curve[m].append((lo + 1, fr))
                cells.append(f"{100 * fr:.0f} % | {100 * sum(r['read'].get(m, False) for r in b) / n:.0f} %")
            print(f"| {lo}..{lo + 2} | {n} | {100 * sum(r['det'] for r in b) / n:.0f} % | " + " | ".join(cells) + " |")
        print()
        s50 = []
        for m in models:
            c = curve[m]
            x50 = next((c[i - 1][0] + (0.5 - c[i - 1][1]) / (c[i][1] - c[i - 1][1]) * (c[i][0] - c[i - 1][0])
                        for i in range(1, len(c)) if c[i - 1][1] < 0.5 <= c[i][1]), None)
            s50.append(f"{m} {x50:+.1f} dB" if x50 is not None else f"{m} n/a")
        print("SNR at 50 % found: " + ", ".join(s50) + "\n")
    print("| model | found | false / h | busts / h |")
    print("|---|---|---|---|")
    for m in models:
        print(f"| {m} | {sum(r['found'].get(m, False) for r in st_rows)} / {len(st_rows)} | {fals[m] / hours:.0f} | "
              f"{bust[m] / hours:.0f} |")
    print()
    for x, y in a.sign:
        for lab, sel in (("all", lambda r: True), ("SNR < 0 dB", lambda r: r["snr"] < 0),
                         ("-12..-4 dB", lambda r: r["snr"] < -4)):
            rows = [r for r in st_rows if sel(r)]
            ox = sum(r["found"].get(x, False) and not r["found"].get(y, False) for r in rows)
            oy = sum(r["found"].get(y, False) and not r["found"].get(x, False) for r in rows)
            print(f"- {lab}: {x} vs {y}: found only by {x} {ox}, only by {y} {oy} (p = {sign_p(ox, oy):.3g}); "
                  f"found {sum(r['found'].get(x, False) for r in rows)} vs {sum(r['found'].get(y, False) for r in rows)}"
                  f" of {len(rows)}")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--seeds", default="1-12")
    mk.add_argument("--stations", type=int, default=40)
    mk.add_argument("--dur", type=float, default=300.0)
    mk.add_argument("--out", required=True)
    mk.add_argument("--lowband", action="store_true", help="QRN crashes + crackle and close neighbours (sl<seed>)")
    sc = sub.add_parser("score")
    sc.add_argument("--truth", required=True)
    sc.add_argument("--runs", required=True)
    sc.add_argument("--sign", nargs=2, action="append", default=[], metavar=("A", "B"))
    a = ap.parse_args()
    if a.cmd == "make":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        calls = call_list() if a.stations else []
        for s in seeds_of(a.seeds):
            make_piece(s, a.stations, a.dur, calls, out, a.lowband)
    else:
        score(a)


if __name__ == "__main__":
    main()
