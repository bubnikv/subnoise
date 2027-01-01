"""Blind skimmer replay on OK1HRA's CQ WW IQ: find CW lines, decode them, spot calls, score against the air.

    python -I scripts/skimmer_replay.py --piece hd-20m-20261129-084400Z.cf32 --t0 600 --dur 300 \
        --models e04=onnx:ref/deepcw-engine/model_narrow.onnx run16_real=checkpoints/run16_real/last.pt \
        --out runs/skimmer/v0_20m

No spot information is used to find or decode signals (unlike ok1hra_spots.py, which decodes known spots):
1. lines: a 25 Hz / 20 ms spectrogram of the 96 kHz IQ, each bin against its own noise floor (20th percentile);
   key-down frames > 12 dB; bins active in >= 20 % of a 1 s cell; cells joined in time (gaps < 6 s) and frequency
   (+-2 bins) into transmissions; each transmission's line refined to the strongest 12.5 Hz peak;
2. decoding: each transmission (1 s pre-roll and post-roll) rendered to 8 kHz audio at its line (as cw-morse1),
   decoded by every model;
3. spots: call-shaped tokens (eval_falsetext.CALL_RE) with frequency and time, one per (call, 1 kHz) per 10 min.
Scores per model (and for IonoSpotter's own live spots in the slice, the local feed):
- confirmed: a spot whose call CW Skimmer (same receiver) or RBN spotted on the band within +-1 kHz, +-5 min;
- bust: unconfirmed but one edit from a confirmed call within +-1 kHz;
- unconfirmed: the rest (false spots or calls nobody else heard: adjudicate by listening);
- recall: CW Skimmer's spots in the slice (call, 1 kHz) found by the model within +-1 kHz;
- CPU seconds of decoding per audio second of the slice.
Local data (OK1HRA's recordings): local evaluation only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

NFFT, HOP = 3840, 1920            # 25 Hz bins, 20 ms frames at 96 kHz


def spectrogram(iq: np.ndarray) -> np.ndarray:
    """[frames, NFFT] power (float32), fftshifted: column j = frequency (j - NFFT/2) * 25 Hz from the centre."""
    w = np.hanning(NFFT).astype(np.float32)
    nfr = (len(iq) - NFFT) // HOP + 1
    out = np.empty((nfr, NFFT), np.float32)
    for a in range(0, nfr, 512):
        b = min(nfr, a + 512)
        idx = np.arange(a, b)[:, None] * HOP + np.arange(NFFT)[None, :]
        seg = iq[idx] * w
        out[a:b] = np.fft.fftshift(np.abs(np.fft.fft(seg, axis=1)) ** 2, axes=1)
    return out


def find_transmissions(P: np.ndarray, rate: float, min_db=12.0, active=0.2, gap_s=6.0, min_cells=3):
    """-> [(t0, t1, f_offset_hz)] from the spectrogram (times in s from the slice start)."""
    floor = np.percentile(P, 20, axis=0) + 1e-20
    keyed = P > floor * 10 ** (min_db / 10)
    fpc = int(round(1.0 / (HOP / rate)))                      # frames per 1 s cell
    nc = keyed.shape[0] // fpc
    cell = keyed[:nc * fpc].reshape(nc, fpc, -1).mean(1) > active   # [cells, bins]
    # local maxima in frequency only (a keyed line spreads over a few bins)
    score = P[:nc * fpc].reshape(nc, fpc, -1).mean(1)
    peak = cell & (score >= np.roll(score, 1, 1)) & (score >= np.roll(score, -1, 1))
    events, open_ = [], {}                                     # bin -> [t0_cell, last_cell, bins]
    for c in range(nc):
        for j in np.flatnonzero(peak[c]):
            key = next((k for k in open_ if abs(k - j) <= 2), None)
            if key is None:
                open_[j] = [c, c, [j]]
            else:
                e = open_.pop(key)
                e[1] = c
                e[2].append(j)
                open_[int(np.median(e[2]))] = e
        for k in [k for k, e in open_.items() if c - e[1] > gap_s]:
            events.append(open_.pop(k))
    events += list(open_.values())
    out = []
    for c0, c1, bins in events:
        if len(bins) < min_cells:                               # at least min_cells active seconds
            continue
        j = int(np.median(bins))
        out.append((c0 * 1.0, (c1 + 1) * 1.0, (j - NFFT // 2) * rate / NFFT))
    return sorted(out)


def find_transmissions_v2(P: np.ndarray, rate: float, min_db=2.0, gap_s=6.0, min_cells=3):
    """Detector v2 (runs/offair/callfind_preregistered.txt A): a 1 s cell is active when its MEAN power exceeds the
    bin's mean noise by min_db. The mean noise is v1's floor (20th percentile of the 20 ms frame power, robust to a
    station keyed all slice long: its key-up frames) / 0.223 (an exponential's 20th percentile is 0.223 of its mean).
    Averaging ~50 frames before the decision is what buys the sensitivity; peaks, joining and min_cells as v1."""
    # amendment (before any v2 result): each frame divided by its median over all bins first. A lightning crash is
    # broadband and lifts every bin of its frames (unnormalised, 1 s cell means fired 6879 times in 5 min of
    # synthetic QRN); CW lines fill a few bins of 3840, so the median is the frame's noise.
    P = P / (np.median(P, axis=1, keepdims=True) + 1e-20)
    noise = (np.percentile(P, 20, axis=0) + 1e-20) / 0.223
    fpc = int(round(1.0 / (HOP / rate)))
    nc = P.shape[0] // fpc
    score = P[:nc * fpc].reshape(nc, fpc, -1).mean(1)
    cell = score > noise * 10 ** (min_db / 10)
    peak = cell & (score >= np.roll(score, 1, 1)) & (score >= np.roll(score, -1, 1))
    events, open_ = [], {}
    for c in range(nc):
        for j in np.flatnonzero(peak[c]):
            key = next((k for k in open_ if abs(k - j) <= 2), None)
            if key is None:
                open_[j] = [c, c, [j]]
            else:
                e = open_.pop(key)
                e[1] = c
                e[2].append(j)
                open_[int(np.median(e[2]))] = e
        for k in [k for k, e in open_.items() if c - e[1] > gap_s]:
            events.append(open_.pop(k))
    events += list(open_.values())
    out = []
    for c0, c1, bins in events:
        if len(bins) < min_cells:
            continue
        j = int(np.median(bins))
        out.append((c0 * 1.0, (c1 + 1) * 1.0, (j - NFFT // 2) * rate / NFFT))
    return sorted(out)


UNGLUE = False      # --unglue (with --rescore): calls inside tokens whose word spaces were lost


def unglue(tok: str, known):
    """Pieces of a glued token ('TU4L5O', 'AD4ESRK3GI', 'EA4RKCEA4RKC') that are calls the same decoder also
    decoded as clean tokens near this frequency (known): every occurrence, longest first, non-overlapping."""
    out, i = [], 0
    while i < len(tok) - 2:
        for b in range(min(len(tok), i + 8), i + 2, -1):
            if tok[i:b] in known:
                out.append(tok[i:b])
                i = b
                break
        else:
            i += 1
    return out


def posteriors(d, z, mag, with_key: bool = False):
    """Per-frame CTC log-probabilities [T, 42] of one transmission as decoder d sees it (--save-post): the one-pass
    C kernel's stream, or (a window decoder, e04) the plain splice of L/G/S 1/2/3 windows. with_key: (log-probs,
    key-down logits [T] of the one-pass kernel (the release decode's silence rule reads them), None otherwise)."""
    from subnoise.eval.decoder import Stitch, TileMaker, splice, tiles_for_over
    if getattr(d, "onepass", False):
        from subnoise.streaming import stream_features
        f = stream_features(mag, TileMaker(mag, "running").running, d.fps)
        lp, kl = d.k.run(np.ascontiguousarray(f.transpose(1, 0, 2)), block=64)
        lp = np.asarray(lp, np.float32)
        return (lp, None if kl is None else np.asarray(kl, np.float32)) if with_key else lp
    tiles, plan = tiles_for_over(z if d.wants_complex else mag, Stitch(), d.fps, d.norm, d.repr)
    lp = splice(d._run(tiles), plan).astype(np.float32)
    return (lp, None) if with_key else lp


def spots_of(text: str, f_hz: float, t_s: float, despace: bool = True):
    """Call-shaped tokens; despace: also runs of 3-8 single-character tokens joined (a slow or Farnsworth sender's
    'O K 1 A B C', as SDRIAK's call extractor's despace option), the longest valid join per run start."""
    from eval_falsetext import CALL_RE
    from eval_offair import norm
    toks = norm(text).split()
    out = [(tok, f_hz, t_s) for tok in toks if CALL_RE.match(tok)]
    if despace:
        i = 0
        while i < len(toks):
            if len(toks[i]) != 1:
                i += 1
                continue
            j = i
            while j < len(toks) and len(toks[j]) == 1:
                j += 1
            best = None
            for a in range(i, j):
                for b in range(j, a + 2, -1):          # longest first, at least 3 characters
                    cand = "".join(toks[a:b])
                    if b - a <= 8 and CALL_RE.match(cand):
                        best = cand
                        break
                if best:
                    out.append((best, f_hz, t_s))
                    best = None
            i = j
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--piece", required=True)
    ap.add_argument("--t0", type=float, default=0.0, help="slice start, s from the piece start")
    ap.add_argument("--dur", type=float, default=300.0)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=spec as eval_offair (@kernel,onepass: the live streaming decoder in C, one stream per "
                         "transmission, bin re-picked every 3 s); @full: one forward pass over each whole "
                         "transmission with ONE bin and plain greedy decoding (not the live decoder), @full,beam: "
                         "plus the CTC prefix beam search")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rescore", action="store_true", help="score an existing decodes.jsonl in --out (spot time = "
                                                                    "the transmission's start)")
    ap.add_argument("--unglue", action="store_true", help="also call-shaped pieces of glued tokens (see unglue)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="v1", help="v1 (default: 12 dB per 20 ms frame) | v2[:MIN_DB] (1 s cell mean "
                                                        "over the mean noise; runs/offair/callfind_preregistered.txt)")
    ap.add_argument("--no-refs", action="store_true", help="no on-air references (a synthetic piece: --piece is a path "
                                                           "to a .cf32 with its .meta; scored by synth_band.py)")
    ap.add_argument("--save-post", default="", help="comma-separated model names: also write their per-frame "
                    "log-probabilities of every transmission to posts.npz in --out (fp16; repeat combining, "
                    "runs/offair/combine_preregistered.txt)")
    ap.add_argument("--cache", default=None,
                    help="directory of per-slice transmission caches (times, frequency, the STFT of each transmission): "
                         "written on the first replay of a slice, read by later ones (detection, line refinement and "
                         "rendering skipped; the decodes are identical). Not for decoders that read the audio.")
    a = ap.parse_args()
    global UNGLUE
    UNGLUE = a.unglue
    if a.unglue and not a.rescore:
        ap.error("--unglue works on the saved decodes: use it with --rescore")
    import torch
    torch.set_num_threads(a.threads)
    import decode_wav as dw
    import eval_offair as eo
    from ok1hra_spots import find_piece, meta, refine, render, slice_references
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    cf = Path(a.piece) if a.no_refs else find_piece(a.piece)
    mt = meta(Path(str(cf) + ".meta"))
    rate = mt["rate"]
    mm = np.memmap(cf, np.complex64, "r")
    s0, s1 = int(a.t0 * rate), int(min(len(mm), (a.t0 + a.dur) * rate))
    iq = np.asarray(mm[s0:s1])
    T0 = mt["start"] + a.t0
    spots = collections.defaultdict(list)
    cpu = collections.Counter()
    if a.rescore:
        tx = [json.loads(l) for l in open(Path(a.out) / "decodes.jsonl")]
        for rec in tx:
            for m, h in rec["hyp"].items():
                spots[m] += spots_of(h, rec["khz"] * 1e3, rec["t0"])
        if UNGLUE:
            from eval_offair import norm
            for m in list(spots):
                clean = collections.defaultdict(set)
                for c_, f_, _ in spots[m]:
                    for d in (-1, 0, 1):
                        clean[round(f_ / 1e3) + d].add(c_)
                extra = []
                for rec in tx:
                    if m not in rec["hyp"]:
                        continue
                    kn = clean[round(rec["khz"])]
                    for tok in norm(rec["hyp"][m]).split():
                        if len(tok) > 4 and tok not in kn:
                            extra += [(c_, rec["khz"] * 1e3, rec["t0"]) for c_ in unglue(tok, kn)]
                spots[m] += extra
    t = time.time()
    dtag = "" if a.detector == "v1" else "_" + a.detector.replace(":", "")
    cache_f = Path(a.cache) / f"{Path(a.piece).stem}_{a.t0:.0f}_{a.dur:.0f}{dtag}.npz" if a.cache else None
    cached = None
    if not a.rescore and cache_f is not None and cache_f.exists():
        with np.load(cache_f) as zc:
            cached = (zc["meta"], zc["off"], zc["z"])
        tx = [tuple(r[:3]) for r in cached[0]]
        print(f"{len(tx)} transmissions in {a.dur:.0f} s (cache {cache_f})", flush=True)
    elif not a.rescore:
        P = spectrogram(iq)
        if a.detector == "v1":
            tx = find_transmissions(P, rate)
        else:
            _, _, db = a.detector.partition(":")
            tx = find_transmissions_v2(P, rate, **({"min_db": float(db)} if db else {}))
        del P
        print(f"{len(tx)} transmissions in {a.dur:.0f} s ({time.time() - t:.0f} s)", flush=True)
    to_cache = [] if (cache_f is not None and cached is None and not a.rescore) else None
    if not a.rescore:
        full = {}
        specs = []
        for sp_ in a.models:
            name, path = sp_.split("=", 1)
            path, _, opts = path.partition("@")
            o = [x for x in opts.split(",") if x]
            if "full" in o:
                m_ = dw.load_model(None, path[5:]) if path.startswith("onnx:") else dw.load_model(path, None)
                full[name] = (m_.eval(), "beam" in o)
            else:
                specs.append(sp_)
        decs = eo.load_models(specs) if specs else {}
        if cached is not None and any(not getattr(d, "onepass", False) and not isinstance(d, Decoder)
                                      for d in decs.values()):
            raise SystemExit("--cache: a decoder here reads the audio, which the cache does not keep")
        os.makedirs(a.out, exist_ok=True)
    save_post = [m for m in a.save_post.split(",") if m]
    posts = {}
    with open(Path(a.out) / ("decodes.jsonl" if not a.rescore else "rescore.tmp"), "w") as fo:
        for k, (t0, t1, f_off) in enumerate([] if a.rescore else tx):
            if cached is not None:                  # meta rows: the record's t0, t1, kHz, audio samples
                z, x, xlen = cached[2][cached[1][k]:cached[1][k + 1]], None, int(cached[0][k][3])
                rec = {"t0": float(t0), "t1": float(t1), "khz": float(f_off), "hyp": {}}
            else:
                a0, a1 = max(0, int((t0 - 1) * rate)), min(len(iq), int((t1 + 1) * rate))
                seg = iq[a0:a1]
                f_ref = refine(seg, rate, f_off, span=25.0)
                x = render(seg, rate, f_ref)
                z = stft_complex(dw.to_tile_rate(x, 8000, 700.0), WIDE)
                xlen = len(x)
                rec = {"t0": T0 + a0 / rate, "t1": T0 + a1 / rate, "khz": (mt["center"] + f_ref) / 1e3, "hyp": {}}
                if to_cache is not None:
                    to_cache.append((rec["t0"], rec["t1"], rec["khz"], xlen, z))
            mag = np.abs(z).astype(np.float32)
            for m, (mod, beam) in full.items():
                from subnoise.decode_beam import beam_search, greedy
                from subnoise.eval.decoder import TileMaker
                c = time.process_time()
                tile = TileMaker(mag, mod.cfg.input_norm, "mag")(0, mag.shape[0])
                with torch.no_grad():
                    xt = torch.from_numpy(np.asarray(tile, np.float32))
                    lp_ = mod(xt[None, None] if xt.ndim == 2 else xt[None]).float()[0].numpy()
                txt = beam_search(lp_, beam=16) if beam else greedy(lp_)
                cpu[m] += time.process_time() - c
                rec["hyp"][m] = txt
                spots[m] += spots_of(txt, rec["khz"] * 1e3, rec["t0"])
            for m, d in decs.items():
                c = time.process_time()
                if getattr(d, "onepass", False):        # one stream per transmission (libdcws + libdcwt)
                    timed = [(xlen / 8000, d.decode_many([mag])[0])]
                elif isinstance(d, Decoder):
                    timed = d.decode_timed(z if d.wants_complex else mag)
                else:
                    timed = [(xlen / 8000, d.decode(x, 8000, 700.0))]
                cpu[m] += time.process_time() - c
                rec["hyp"][m] = "".join(tt for _, tt in timed)
                for ts, tt in timed:
                    spots[m] += spots_of(tt, rec["khz"] * 1e3, rec["t0"] + ts)      # Hz, as the references
                if m in save_post:
                    lp, kl = posteriors(d, z, mag, with_key=True)
                    posts[f"{m}__{k}"] = lp.astype(np.float16)
                    if kl is not None:              # the key-down logits (the silence rule; grammar beam re-decodes)
                        posts[f"{m}__{k}__key"] = kl.astype(np.float16)
            fo.write(json.dumps(rec) + "\n")
            if (k + 1) % 50 == 0:
                fo.flush()
                print(f"{k + 1} / {len(tx)} transmissions", flush=True)
    if posts:                                       # written whole, then renamed
        tmp = Path(a.out) / f"posts.tmp{os.getpid()}.npz"
        np.savez(tmp, **posts)
        os.replace(tmp, Path(a.out) / "posts.npz")
    if to_cache:                                    # written whole, then renamed: a cache is complete or absent
        cache_f.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_f.with_name(cache_f.name + f".tmp{os.getpid()}.npz")
        np.savez(tmp, meta=np.array([c[:4] for c in to_cache], np.float64),
                 off=np.cumsum([0] + [len(c[4]) for c in to_cache]), z=np.concatenate([c[4] for c in to_cache]))
        os.replace(tmp, cache_f)
    # references: CW Skimmer on the same receiver, RBN on the band, IonoSpotter's own live spots
    # (outside the feeds' days: the RBN archive, European spotters as the recall truth; see slice_references)
    if a.no_refs:
        Path(a.out, "summary.md").write_text(f"# Blind skimmer replay: {a.piece}, {a.t0:.0f}-{a.t0 + a.dur:.0f} s "
                                             f"({len(tx)} transmissions; detector {a.detector}; no references)\n")
        print(f"{len(tx)} transmissions decoded -> {a.out}/decodes.jsonl (no references)")
        return
    refs = slice_references(mt, T0, T0 + a.dur)
    skim, rbn, iono = refs["skim"], refs["rbn"], refs["iono"]
    if iono:
        spots["ionospotter (live)"] = [(s["call"], s["khz"] * 1e3, s["t"]) for s in iono]
    ref = skim + rbn
    # calls anyone on RBN spotted within +-60 min on any band: an unconfirmed spot of such a call is plausible
    # (a real station nobody reported here and now); the rest of the unconfirmed are probably false
    known = refs["known"]
    skim_in = {(s["call"], round(s["khz"])) for s in skim if T0 <= s["t"] <= T0 + a.dur}
    from subnoise.eval.score import lev
    rows = []
    # spotting policy "x2": a call counts once it was decoded at least twice within +-1 kHz (a skimmer's simplest
    # confirmation); the raw rows spot every call-shaped token
    from subnoise.eval.score import lev as _lev
    for m in list(spots):
        if m.startswith("ionospotter"):
            continue
        sp = spots[m]
        spots[m + " (x2)"] = [u for u in sp if sum(1 for v in sp if v[0] == u[0] and abs(v[1] - u[1]) <= 1e3) >= 2]
        # "policy": decoded in >= 2 separate transmissions (start times >= 3 s apart) within +-1 kHz, and not a
        # one-character variant of a call decoded more often within +-1 kHz (bust suppression)
        cnt = collections.Counter()
        times = collections.defaultdict(set)
        for c_, f_, t_ in sp:
            times[(c_, round(f_ / 1e3))].add(round(t_ / 3))
        def n_tx(c_, f_):
            return len(set().union(*[times.get((c_, round(f_ / 1e3) + d), set()) for d in (-1, 0, 1)]))
        pol = []
        for u in sp:
            k = n_tx(u[0], u[1])
            if k < 2:
                continue
            rivals = {v[0] for v in sp if abs(v[1] - u[1]) <= 1e3 and v[0] != u[0] and _lev(v[0], u[0]) == 1}
            if any(n_tx(r, u[1]) > k for r in rivals):
                continue
            pol.append(u)
        spots[m + " (policy)"] = pol
    for m, sp in spots.items():
        seen, uniq = set(), []
        for call, f, ts in sp:                                   # one per (call, 1 kHz) in the slice
            key = (call, round(f / 1e3))
            if key not in seen:
                seen.add(key)
                uniq.append((call, f / 1e3, ts))
        conf = [u for u in uniq if any(r["call"] == u[0] and abs(r["khz"] - u[1]) <= 1.0 for r in ref)]
        confirmed_calls = {u[0] for u in conf} | {r["call"] for r in ref}
        rest = [u for u in uniq if u not in conf]
        bust = [u for u in rest if any(lev(u[0], c) == 1 and any(r["call"] == c and abs(r["khz"] - u[1]) <= 1.0
                                                                   for r in ref) for c in confirmed_calls)]
        found = {k for k in skim_in if any(u[0] == k[0] and abs(u[1] - k[1]) <= 1.0 for u in uniq)}
        others = [u for u in rest if u not in bust]
        plaus = sum(1 for u in others if u[0] in known)
        rows.append((m, len(uniq), len(conf), len(bust), len(others) - plaus, len(found), cpu.get(m, float("nan")), plaus))
        with open(Path(a.out) / f"spots_{m.replace(' ', '_')}.json", "w") as f:
            json.dump({"confirmed": conf, "bust": bust, "unconfirmed": [u for u in rest if u not in bust]}, f)
    lines = [f"# Blind skimmer replay: {a.piece}, {a.t0:.0f}-{a.t0 + a.dur:.0f} s ({len(tx)} transmissions)\n",
             (f"References: CW Skimmer on the same receiver ({len(skim)} spots in the window +-5 min, "
              f"{len(skim_in)} distinct (call, kHz) in the slice), RBN ({len(rbn)}).\n" if refs["kind"] == "feeds" else
              f"References (RBN archive; no same-receiver reference): European RBN spotters as the recall truth "
              f"({len(skim)} spots in the window +-5 min, {len(skim_in)} distinct (call, kHz) in the slice), "
              f"all RBN ({len(rbn)}). The 'CW Skimmer recall' column is recall of these.\n"),
             "| decoder | spots | confirmed | plausible (on RBN +-1 h) | busts | likely false | CW Skimmer recall | CPU s / audio s |",
             "|---|---|---|---|---|---|---|---|"]
    for m, n, c, b, u, fnd, cs, pl in rows:
        lines.append(f"| {m} | {n} | {c} ({100 * c / max(1, n):.0f} %) | {pl} | {b} | {u} ({100 * u / max(1, n):.0f} %) | "
                     f"{fnd} / {len(skim_in)} ({100 * fnd / max(1, len(skim_in)):.0f} %) | {cs / a.dur:.2f} |")
    text = "\n".join(lines)
    print(text)
    (Path(a.out) / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
