"""Real annotated clips under simulated ionospheric channels: real fists and receivers, controlled fading and SNR.

    python -I scripts/eval_faded_real.py --clips 300 --out runs/faded/v1
    python -I scripts/eval_faded_real.py --summary runs/faded/v1/predictions.jsonl

Donors: cw-morse1 test-split clips (recordings held out from our training and from CWformer's), verified, SNR
(250 Hz) >= --min-snr, with measured marks, at most 8 s. For each clip (padded 1 s each side with noise shaped like
its own noise):
1. separate the signal: shift the clip's tone to complex baseband, band-limit to +-60 Hz, gate with the measured
   marks (+-5 ms, 3 ms raised-cosine edges): the signal estimate s; residual r = clip - s (its noise, receiver
   filter, everything else);
2. pass s through our channel simulator (subnoise.sim.channel.apply_channel: Watterson paths with Gaussian
   Doppler; mean power preserved, so SNR is the mean over the fading);
3. add noise shaped like the clip's own noise until the key-down SNR in 250 Hz around the tone (the dataset's
   reference; ours is 500 Hz, about 3 dB lower for white noise) reaches the target; clips already noisier than
   the target are skipped at that point;
4. decode with every model as eval_offair does, but with the clip's known tone as the pitch for all decoders.
Checks: "removed" (the residual alone: separation quality, should decode to nothing) and "static" at the clip's own
SNR (should match the original clip). Labels are the clip's text unchanged (characters a deep fade made inaudible
stay in the reference: a decoder cannot copy them).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import json
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import decode_wav as dw  # noqa: E402
import eval_offair as eo  # noqa: E402
from prep_real_clips import shaped_noise  # noqa: E402
from subnoise.eval.decoder import WIDE, Decoder  # noqa: E402
from subnoise.eval.score import lev  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402
from subnoise.sim.channel import PRESETS, ChannelModel, Path as ChPath, apply_channel  # noqa: E402

CW = Path("/mnt/data/subnoise/cw-morse1")
FS = 8000
PAD_S = 1.0
CHANNELS = {
    "static": PRESETS["static"],
    "ccir_good (0.1 Hz)": PRESETS["ccir_good"],
    "ccir_moderate (0.5 Hz)": PRESETS["ccir_moderate"],
    "ccir_poor (1 Hz)": PRESETS["ccir_poor"],
    "flat 3 Hz": ChannelModel("flat3", [ChPath(0.0, 3.0)]),
    "ccir_flutter (10 Hz)": PRESETS["ccir_flutter"],
}
DEFAULT_MODELS = ["e04=onnx:ref/deepcw-engine/model_narrow.onnx", "run8=checkpoints/run8/best.pt",
                  "run8g=checkpoints/run8/best.pt@wgate=0.7,wctx=3", "cwformer=cwformer:"]


def band(x, f0, half, fs=FS):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    X[np.abs(f - f0) > half] = 0
    return np.fft.irfft(X, len(x))


def separate(x, f0, marks_s, fs=FS):
    """-> (complex baseband signal estimate s [n], residual r [n], gate [n])"""
    n = len(x)
    t = np.arange(n) / fs
    z = x * np.exp(-2j * np.pi * f0 * t)
    Z = np.fft.fft(z)
    f = np.fft.fftfreq(n, 1 / fs)
    Z[np.abs(f) > 60.0] = 0
    zb = np.fft.ifft(Z)
    g = np.zeros(n)
    for a, b in marks_s:
        g[max(0, int((a - 0.005) * fs)):min(n, int((b + 0.005) * fs))] = 1.0
    k = int(0.003 * fs)
    win = np.hanning(2 * k + 1)
    g = np.clip(np.convolve(g, win / win.sum(), "same"), 0, 1)
    s = zb * g
    r = x - 2 * np.real(s * np.exp(2j * np.pi * f0 * t))
    return s, r, g


def render(x, f0, marks_s, channel, snr_db, rng):
    """-> (audio, achieved SNR250) or None when the clip is already noisier than snr_db. The noise is set from the
    clip's key-down power before the channel (snr_db is the requested, nominal SNR); "achieved" is measured after
    it: the faded clean component's key-down power over the 250 Hz noise (CODEX follow-up: it used to echo
    snr_db)."""
    n = len(x)
    t = np.arange(n) / FS
    s, r, g = separate(x, f0, marks_s)
    on = g > 0.99
    off = g < 1e-3
    if on.sum() < 100 or off.sum() < 0.2 * FS:
        return None
    p_sig = 2 * np.mean(np.abs(s[on]) ** 2)                       # key-down power of the real sinusoid
    p_noise = np.mean(band(r, f0, 125.0)[off] ** 2)                # residual noise power in 250 Hz
    if channel is None:                                            # "removed": the residual alone
        return r.astype(np.float32), float("nan")
    sf = apply_channel(s.astype(np.complex64), FS, channel, 1, rng)[0]
    y = r + 2 * np.real(sf * np.exp(2j * np.pi * f0 * t))
    p_after = 2 * np.mean(np.abs(sf[on]) ** 2)                     # key-down power after the channel
    if snr_db is None:
        return y.astype(np.float32), 10 * np.log10(p_after / p_noise)
    need = p_sig / 10 ** (snr_db / 10) - p_noise
    if need < 0:
        return None
    w = shaped_noise(r[off].astype(np.float32), n, rng)
    pw = np.mean(band(w, f0, 125.0) ** 2)
    y = y + w * np.sqrt(need / max(pw, 1e-20))
    return y.astype(np.float32), float(snr_db + 10 * np.log10(max(p_after, 1e-30) / p_sig))


def donors(n, min_snr, seed):
    import pyarrow.parquet as pq
    import glob
    db = sqlite3.connect(f"file:{CW / 'annotations.sqlite'}?mode=ro", uri=True)
    rows = []
    for f in sorted(glob.glob(str(CW / "clips" / "test" / "*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=128, columns=["clip_id", "text", "verified",
                                                                             "wav_bytes", "snr_250hz_db",
                                                                             "tone_hz"]):
            for r in batch.to_pylist():
                if not r["verified"] or not eo.norm(r["text"]) or (r["snr_250hz_db"] or -99) < min_snr \
                        or not r["tone_hz"]:
                    continue
                x, fs = eo.read_wav(r["wav_bytes"])
                if fs != FS or len(x) > 8 * FS:
                    continue
                cid = db.execute("select id from clips where clip_id=?", (r["clip_id"],)).fetchone()
                marks = [(a * 1e-6, b * 1e-6) for a, b in db.execute(
                    "select start_us, end_us from marks where clip=? order by symbol_index, mark_index",
                    (cid[0],))] if cid else []
                if marks:
                    rows.append((r["clip_id"], r["text"], x, float(r["tone_hz"]), marks, r["snr_250hz_db"]))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))[:n]
    return [rows[i] for i in sorted(idx)]


def run(a):
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    decs = eo.load_models(a.models)
    path = Path(a.out) / "predictions.jsonl"
    done = {(d["clip_id"], d["channel"], d["snr"]) for d in map(json.loads, open(path))} if path.exists() else set()
    clips = donors(a.clips, a.min_snr, a.seed)
    print(f"{len(clips)} donor clips", flush=True)
    conds = [("removed", None)] + [("static", None)] + [(c, s) for c in CHANNELS for s in a.snrs]
    t0 = time.time()
    with open(path, "a") as fo:
        for k, (cid, text, x, tone, marks, snr0) in enumerate(clips):
            rng = np.random.default_rng([a.seed, k])
            pad = int(PAD_S * FS)
            xp = np.concatenate([shaped_noise(x, pad, rng), x, shaped_noise(x, pad, rng)])
            mk = [(s + PAD_S, e + PAD_S) for s, e in marks]
            for name, snr in conds:
                key = (cid, name if snr is not None or name == "removed" else "static-own", snr)
                if key in done:
                    continue
                ch = None if name == "removed" else CHANNELS[name]
                out = render(xp, tone, mk, ch, snr, np.random.default_rng([a.seed, k, zlib.crc32(name.encode()),
                                                                            int(snr or 99)]))
                if out is None:
                    continue
                y, achieved = out
                z = stft_complex(dw.to_tile_rate(y, FS, tone), WIDE)
                mag = np.abs(z).astype(np.float32)
                hyp = {}
                for m, d in decs.items():
                    hyp[m] = ("".join(t for _, t in d.decode_timed(z if d.wants_complex else mag))
                              if isinstance(d, Decoder) else d.decode(y, FS, tone))
                fo.write(json.dumps({"clip_id": cid, "channel": key[1], "snr": snr, "achieved": achieved,
                                     "snr0": snr0, "ref": text, "hyp": hyp}) + "\n")
            fo.flush()
            if (k + 1) % 10 == 0:
                print(f"{k + 1} clips, {time.time() - t0:.0f} s", flush=True)
    summary(path, Path(a.out) / "summary.md")


def summary(path, out_md=None):
    rows = [json.loads(l) for l in open(path)]
    models = list(rows[0]["hyp"]) if rows else []
    tot = collections.defaultdict(lambda: [0, 0])
    false = collections.Counter()
    nrem = 0
    for r in rows:
        if r["channel"] == "removed":
            nrem += 1
            for m in models:
                false[m] += len(eo.norm(r["hyp"][m]).replace(" ", ""))
            continue
        ref = eo.norm(r["ref"])
        for m in models:
            t = tot[(r["channel"], r["snr"], m)]
            t[0] += len(ref)
            t[1] += lev(ref, eo.norm(r["hyp"][m]))
    keys = sorted({(c, s) for c, s, _ in tot}, key=lambda cs: (list(CHANNELS).index(cs[0]) if cs[0] in CHANNELS
                                                                else -1, -(cs[1] if cs[1] is not None else 99)))
    lines = [f"# Real clips under simulated channels ({path})\n", "CER; SNR is key-down SNR in 250 Hz (ours 500 Hz "
             "is ~3 dB lower); static-own = the clip's own SNR, no channel\n",
             "| channel | SNR250 dB | clips | " + " | ".join(models) + " |", "|---|---|---|" + "---|" * len(models)]
    for c, s in keys:
        n = sum(1 for r in rows if r["channel"] == c and r["snr"] == s)
        lines.append(f"| {c} | {s if s is not None else '-'} | {n} | " + " | ".join(
            f"{100 * tot[(c, s, m)][1] / max(1, tot[(c, s, m)][0]):.1f} %" for m in models) + " |")
    lines.append(f"\nSignal removed (residual only, {nrem} clips): characters printed: " +
                 ", ".join(f"{m} {false[m]}" for m in models))
    text = "\n".join(lines)
    print(text)
    if out_md:
        Path(out_md).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--clips", type=int, default=300)
    ap.add_argument("--min-snr", type=float, default=15.0)
    ap.add_argument("--snrs", type=float, nargs="+", default=[12.0, 6.0, 3.0, 0.0])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/faded/v1")
    ap.add_argument("--summary")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    else:
        run(a)


if __name__ == "__main__":
    main()
