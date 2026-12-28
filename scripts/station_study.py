"""What real CW transmissions look like, weighted towards the hard ones: SNR, keying, frequency drift and jitter,
chirp, phase coherence within marks and across gaps — from OK1HRA's IQ (contest and ordinary days).

    python -I scripts/station_study.py --iq /mnt/data/subnoise/ok1hra/iq-2026-12-18 ... --spans 2 \
        --out runs/station_study/v1/part_a.jsonl

Transmissions are found blindly (no CW Skimmer spots: those are biased to strong, decodable contest stations) in
contiguous 10-minute spans (consecutive 60 s chunks, so a station's overs can be linked over minutes), with a low
detection threshold (8 dB over the bin's floor in 25 Hz), and sampled evenly over the SNR quartiles of each chunk
so weak signals are as well represented as strong ones. Per transmission (>= 3 s): the line refined, shifted to
baseband (1 kHz, +-150 Hz), then
- SNR500 (key-down over floor in a +-25 Hz band, referred to 500 Hz);
- marks (hysteresis on the envelope), keying: dit (shorter mark cluster), WPM, dah/dit ratio, timing spread (CV of
  dits, dahs, element gaps);
- frequency per mark (phase slope over the mark's middle), drift within the over (linear fit, Hz/s), the residual
  jitter (Hz rms: Doppler wander, chirp, instability), chirp (first 10 ms against the rest of each mark, Hz);
- coherence within marks: |<y(t) y*(t+tau)>| / <|y|^2> after the over's frequency, tau 10 / 20 / 40 ms (Doppler
  spread shortens it), and across gaps as scripts/phase_coherence.py (element / letter / word gaps, scrambled null);
- the absolute frequency and time, for linking a station's overs (scripts/station_study_report.py).
Validity floors: coherence from SNR500 3 dB (noise-corrected), keying statistics from 6 dB, frequency / drift /
jitter / chirp from 10 dB; weaker transmissions are counted (occurrence) but not measured. Marks come from a
decoder's key-down head (--key-model), their edges refined on the envelope. Only the IARU Region 1 CW sub-bands (wide recordings also hold FT8, beacons and digital modes). SNR from the
marks' vs the gaps' power; the frequency line (drift) from 2 s blocks' zoom spectra of the marks (to ~3 dB); jitter
and chirp from per-mark phase slopes about that line (>= 10 dB). Calibrated with scripts/station_study_calib.py.
One JSON line per transmission.
OK1HRA's recordings: local evaluation only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
FS = 1000          # baseband rate


def baseband(iq, rate, f_off, half_bw=150.0):
    n = len(iq)
    X = np.fft.fft(iq.astype(np.complex128) * np.exp(-2j * np.pi * f_off * np.arange(n) / rate))
    f = np.fft.fftfreq(n, 1 / rate)
    X[np.abs(f) > half_bw] = 0
    m = int(round(n * FS / rate))
    Y = np.concatenate([X[:m // 2], X[-(m - m // 2):]])
    return np.fft.ifft(Y) * (m / n)


def lowpass(y, half_bw):
    Y = np.fft.fft(y)
    f = np.fft.fftfreq(len(y), 1 / FS)
    Y[np.abs(f) > half_bw] = 0
    return np.fft.ifft(Y)


def key_marks(model, iq, rate, f_off, t_pad):
    """Marks from a decoder's key-down head (robust near 0 dB, where an envelope threshold splits marks): the
    8 kHz render at the line (ok1hra_spots.render), the model's 3-bin tile, key-down probability > 0.5 per 30 ms
    output frame -> [(start_ms, end_ms)] relative to the baseband's start."""
    import torch
    import decode_wav as dw
    from ok1hra_spots import render
    from subnoise.eval.decoder import WIDE, TileMaker
    from subnoise.features import stft_complex
    x = render(iq, rate, f_off)
    mag = np.abs(stft_complex(dw.to_tile_rate(x, 8000, 700.0), WIDE)).astype(np.float32)
    tile = TileMaker(mag, model.cfg.input_norm, "mag")(0, mag.shape[0])
    f = torch.from_numpy(np.ascontiguousarray(tile, np.float32))[None]
    with torch.no_grad():
        _, key, _ = model(f, return_aux=True)
    on = (key[0].numpy() > 0.0).astype(int)
    d = np.diff(np.concatenate([[0], on, [0]]))
    return [(30.0 * a - 15.0, 30.0 * b - 15.0) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]


def analyse(y, km=None):
    """Baseband y (1 kHz, the line at ~0 Hz) -> dict of measurements, or None when it does not look like CW.
    Frequency, drift, jitter and chirp only at SNR500 >= 10 dB (below, per-mark phase slopes are noise-dominated);
    coherence in the +-25 Hz band, corrected for the noise share (S + N) / S of that band."""
    yn = lowpass(y, 25.0)
    env = np.convolve(np.abs(yn), np.ones(8) / 8, mode="same")
    lo, hi = np.percentile(env, 20), np.percentile(env, 90)
    if hi <= 1.4 * lo:
        return None
    s_over_n = max(hi ** 2 - lo ** 2, 1e-30) / max(lo ** 2, 1e-30)      # in the +-25 Hz band (50 Hz)
    snr500 = 10 * np.log10(s_over_n) - 10.0
    on_t, off_t = lo + 0.5 * (hi - lo), lo + 0.3 * (hi - lo)
    if km is not None:                                     # the key head's marks, edges refined on the envelope
        raw = []
        for a_ms, b_ms in km:
            a0, b0 = int(max(0, a_ms - 20)), int(min(len(env), b_ms + 20))
            if b0 - a0 < 10:
                continue
            seg = env[a0:b0] > lo + 0.4 * (hi - lo)
            idx = np.flatnonzero(seg)
            if len(idx):
                raw.append([a0 + idx[0], a0 + idx[-1] + 1])
    state, a = False, 0
    raw = raw if km is not None else []
    for i, e in (enumerate(env) if km is None else ()):  # hysteresis (without a key head)
        if not state and e > on_t:
            state, a = True, i
        elif state and e < off_t:
            state = False
            raw.append([a, i])
    marks = []
    for m in raw:                                          # merge dropouts < 10 ms, drop marks < 18 ms
        if marks and m[0] - marks[-1][1] < 10:
            marks[-1][1] = m[1]
        else:
            marks.append(m)
    marks = [(a, b) for a, b in marks if b - a >= 18]
    if len(marks) < 8:
        return None
    # SNR from the marks' and the gaps' power in the +-25 Hz band (unbiased; the percentile levels only key)
    pw = np.abs(yn) ** 2
    onm = np.zeros(len(yn), bool)
    offm = np.zeros(len(yn), bool)
    for a, b in marks:
        onm[a + 5:max(a + 5, b - 5)] = True
    dit0 = float(np.median([b - a for a, b in marks]))      # ~ a dit (more dits than dahs)
    for (a0, b0), (a1, b1) in zip(marks[:-1], marks[1:]):  # letter / word gaps, 25 ms from the marks (filter
        if a1 - b0 >= 2.5 * dit0:                            # ringing); median: robust to missed (faded) marks
            offm[b0 + 25:max(b0 + 25, a1 - 25)] = True
    if onm.sum() < 50 or offm.sum() < 50:
        return None
    p_on, p_off = float(pw[onm].mean()), float(np.median(pw[offm]) / np.log(2.0))
    s_over_n = max(p_on - p_off, 1e-30) / max(p_off, 1e-30)
    snr500 = 10 * np.log10(s_over_n) - 10.0
    dur = np.array([b - a for a, b in marks], float)
    gaps = np.array([marks[k + 1][0] - marks[k][1] for k in range(len(marks) - 1)], float)
    duty = dur.sum() / (marks[-1][1] - marks[0][0])
    ld = np.log(dur)
    c1, c2 = np.percentile(ld, 25), np.percentile(ld, 85)    # 2-means on log duration
    lab = np.zeros(len(ld), bool)
    for _ in range(10):
        lab = np.abs(ld - c1) > np.abs(ld - c2)
        if lab.all() or (~lab).all():
            break
        c1, c2 = ld[~lab].mean(), ld[lab].mean()
    dits, dahs = dur[~lab], dur[lab] if lab.any() else np.array([])
    dit = float(np.median(dits))
    if snr500 < 3.0 or not (20.0 <= dit <= 200.0) or not (0.15 <= duty <= 0.8) or len(dahs) < 2:
        return None                                        # not CW-like (6-60 WPM, keyed duty, dits and dahs)
    eg = gaps[gaps < 2.0 * dit]
    cv = lambda v: round(float(np.std(v) / np.mean(v)), 3) if len(v) >= 3 else None   # noqa: E731
    out = dict(snr500=round(float(snr500), 1), marks=len(marks), duty=round(float(duty), 2))
    if snr500 >= 6.0:                                      # validity floor of the keying statistics
        out.update(dit_ms=round(dit, 1), wpm=round(1200.0 / dit, 1), dahdit=round(float(np.median(dahs) / dit), 2),
                   cv_dit=cv(dits), cv_dah=cv(dahs), cv_egap=cv(eg))
    # the frequency line from 2 s blocks: zoom spectrum of the marks (+-20 Hz, 0.05 Hz) -> robust to ~3 dB
    fline = None
    bt, bf, bw = [], [], []
    fg = np.arange(-20.0, 20.0001, 0.05)
    for b0 in range(marks[0][0], marks[-1][1], 2000):
        sl = slice(b0, min(b0 + 2000, len(yn)))
        idx = np.flatnonzero(onm[sl]) + b0
        if len(idx) < 300:
            continue
        tz = idx / FS
        Z = np.abs(np.exp(-2j * np.pi * np.outer(fg, tz)) @ yn[idx]) ** 2
        k = int(np.argmax(Z))
        if 0 < k < len(fg) - 1:                            # parabolic refinement
            y0, y1, y2 = Z[k - 1], Z[k], Z[k + 1]
            den_ = y0 - 2 * y1 + y2
            fk = fg[k] + (0.5 * (y0 - y2) / den_ * 0.05 if den_ != 0 else 0.0)
        else:
            fk = fg[k]
        bt.append(tz.mean()); bf.append(fk); bw.append(len(idx))
    if len(bf) >= 2:
        fline = np.polyfit(bt, bf, 1, w=np.sqrt(bw))
        out.update(drift_hz_s=round(float(fline[0]), 3), f_mean=round(float(np.average(bf, weights=bw)), 2),
                   blocks=len(bf))
    elif len(bf) == 1:
        fline = np.array([0.0, bf[0]])
        out.update(f_mean=round(float(bf[0]), 2), blocks=1)
    if snr500 >= 10.0:                                     # per mark: phase slope over its middle (jitter, chirp)
        ft, ff, fw, chirp = [], [], [], []
        for a, b in marks:
            seg = yn[a + 5:b - 5]
            if len(seg) < 20:
                continue
            ph = np.unwrap(np.angle(seg))
            t = np.arange(len(seg)) / FS
            ft.append((a + b) / 2 / FS); ff.append(np.polyfit(t, ph, 1)[0] / (2 * np.pi)); fw.append(len(seg))
            if len(seg) >= 50:
                h = 12
                chirp.append(np.polyfit(t[:h], ph[:h], 1)[0] / (2 * np.pi) - np.polyfit(t[h:], ph[h:], 1)[0] / (2 * np.pi))
        if len(ff) >= 6 and fline is not None:
            ft, ff, fw = np.array(ft), np.array(ff), np.array(fw, float)
            res = ff - np.polyval(fline, ft)               # mark frequencies about the block line
            out["jitter_hz"] = round(float(np.sqrt(np.average(res ** 2, weights=fw))), 2)
        if len(chirp) >= 4:
            out["chirp_hz"] = round(float(np.median(chirp)), 2)
    # derotate by the fitted frequency line (mean + drift): a drift would otherwise read as lost coherence
    tt = np.arange(len(yn)) / FS
    finst = np.polyval(fline, tt) if fline is not None else np.zeros(len(yn))
    yr = yn * np.exp(-2j * np.pi * np.cumsum(finst) / FS)
    corr = (1.0 + s_over_n) / s_over_n                     # noise share of the band
    for tau in (10, 20, 40, 80):
        num = den = 0.0
        for a, b in marks:
            if b - a - 10 > tau + 5:
                sg = yr[a + 5:b - 5]
                num += np.sum(sg[tau:] * np.conj(sg[:-tau]))
                den += np.sum(np.abs(sg[tau:]) ** 2 + np.abs(sg[:-tau]) ** 2) / 2
        if den > 0:
            out[f"coh{tau}"] = round(float(min(1.5, np.abs(num) / den * corr)), 3)
    zs = [((a + b) / 2 / FS, yr[a + 5:b - 5].mean(), a / FS, b / FS) for a, b in marks if b - a >= 25]
    pairs = {"element": [0, 0], "letter": [0, 0], "word": [0, 0]}
    fg = np.linspace(-3, 3, 61)
    for k in range(len(zs) - 1):
        t0, z0, _, e0 = zs[k]
        t1, z1, s1, _ = zs[k + 1]
        g = (s1 - e0) * 1000
        kind = "element" if g < 2.0 * dit else "letter" if g < 5.0 * dit else "word"
        near = [(t, z) for t, z, _, _ in zs if abs(t - (t0 + t1) / 2) <= 1.0]
        best = fg[int(np.argmax([abs(sum(z * np.exp(-2j * np.pi * f * t) for t, z in near)) for f in fg]))]
        d = np.angle(z1 * np.conj(z0) * np.exp(-2j * np.pi * best * (t1 - t0)))
        pairs[kind][0] += 1
        pairs[kind][1] += int(abs(d) < np.pi / 6)
    out["pairs"] = pairs
    return out


CW_SEGMENTS = [(1.810e6, 1.838e6), (3.500e6, 3.570e6), (7.000e6, 7.040e6), (10.100e6, 10.130e6), (14.000e6, 14.070e6),
               (18.068e6, 18.095e6), (21.000e6, 21.070e6), (24.890e6, 24.915e6), (28.000e6, 28.070e6)]   # IARU R1


def in_cw_segment(hz: float) -> bool:
    return any(a <= hz <= b for a, b in CW_SEGMENTS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iq", nargs="+", required=True)
    ap.add_argument("--spans", type=int, default=2, help="10-minute spans per piece")
    ap.add_argument("--per-chunk", type=int, default=24, help="transmissions per 60 s chunk (even over SNR quartiles)")
    ap.add_argument("--pieces", type=int, default=0, help="at most this many pieces (spread over the list); 0 all")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--key-model", default="checkpoints/q7_t256s/best.pt",
                    help="a decoder whose key-down head finds the marks ('' = envelope hysteresis)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ok1hra_spots import meta, refine
    from ok1hra_unlabeled import spectrogram, transmissions
    rng = np.random.default_rng(a.seed)
    model = None
    if a.key_model:
        import torch
        torch.set_num_threads(2)
        from kd_posteriors import load_teacher
        model = load_teacher(str(ROOT / a.key_model), "cpu")[0]
    pieces = sorted(p for d in a.iq for p in Path(d).glob("*.cf32")
                    if (Path(str(p) + ".ok").exists() or not Path(str(p) + ".part").exists()))
    if a.pieces and len(pieces) > a.pieces:
        pieces = [pieces[i] for i in np.linspace(0, len(pieces) - 1, a.pieces).round().astype(int)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(a.out).exists():
        done = {json.loads(l)["chunk"] for l in open(a.out)}
    with open(a.out, "a") as fo:
        for cf in pieces:
            mt = meta(Path(str(cf) + ".meta"))
            rate = mt["rate"]
            mm = np.memmap(cf, np.complex64, "r")
            dur = len(mm) / rate
            for s in np.linspace(0, max(0.0, dur - 600.0), a.spans):
                for c in range(10):
                    s0 = s + 60.0 * c
                    key = f"{cf.name}:{s0:.0f}"
                    if key in done or s0 + 60 > dur:
                        continue
                    seg = np.asarray(mm[int(s0 * rate):int((s0 + 60) * rate)])
                    P, nfft, hop = spectrogram(seg, rate)
                    tx = [t for t in transmissions(P, nfft, hop, rate, min_db=8.0, active=0.15, gap_s=2)
                          if 3.0 <= t[1] - t[0] <= 20.0 and t[0] >= 0.5 and t[1] <= 59.5
                          and 300 < abs(t[2]) < 0.42 * rate and in_cw_segment(mt["center"] + t[2])]
                    if not tx:
                        fo.write(json.dumps({"chunk": key, "n": 0}) + "\n")
                        continue
                    floor = np.median(P, axis=0) + 1e-20
                    lvl = []
                    for t0, t1, f in tx:                       # a quick SNR rank from the spectrogram
                        j = int(round(f / (rate / nfft))) + nfft // 2
                        fr = P[int(t0 * 50):int(t1 * 50), j]
                        lvl.append(10 * np.log10(np.percentile(fr, 90) / floor[j]))
                    q = np.quantile(lvl, [0.25, 0.5, 0.75])
                    bins = np.digitize(lvl, q)
                    pick = []
                    for b in range(4):                          # even over the quartiles
                        idx = np.flatnonzero(bins == b)
                        rng.shuffle(idx)
                        pick += list(idx[:max(1, a.per_chunk // 4)])
                    for i in pick:
                        t0, t1, f = tx[i]
                        iq = seg[int((t0 - 0.5) * rate):int((t1 + 0.5) * rate)]
                        fr = refine(iq, rate, f, span=15.0)
                        km = key_marks(model, iq, rate, fr, 0.5) if model is not None else None
                        r = analyse(baseband(iq, rate, fr), km)
                        if r is None:
                            continue
                        r.update(chunk=key, piece=cf.name, band=cf.name.split("-")[1] if cf.name.startswith("hd-")
                                 else cf.name.split("-")[1], day=cf.name, t=round(mt["start"] + s0 + t0, 1),
                                 dur=round(t1 - t0, 1), hz=round(mt["center"] + fr, 1), rank_db=round(lvl[i], 1))
                        fo.write(json.dumps(r, default=float) + "\n")
                    fo.write(json.dumps({"chunk": key, "n": len(pick)}) + "\n")
                    fo.flush()
                    print(f"{key}: {len(tx)} transmissions, {len(pick)} analysed", flush=True)


if __name__ == "__main__":
    main()
