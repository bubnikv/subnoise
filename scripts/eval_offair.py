"""Decode real off-air CW clips (cw-morse1 Parquet splits) with several models; per-clip predictions + summary.

    python -I scripts/eval_offair.py --split test --pad 0 --out runs/offair/test_cut
    python -I scripts/eval_offair.py --split test --pad 1 --out runs/offair/test_pad1
    python -I scripts/eval_offair.py --split train --stride 10 --out runs/offair/train10_cut
    python -I scripts/eval_offair.py --summary runs/offair/test_cut/predictions.jsonl

Clips are 8 kHz mono with reviewed text (cw-morse1, held out by recording in test/validation). Each clip is read
through decode_wav's front end: the pitch found automatically in 400-1000 Hz (MorseDecode's comparison rule), moved
to 800 Hz, resampled to 3200 Hz, the 11-bin STFT, e04's stitcher. --pad adds that many seconds of the clip's own
noise (its quietest 20 % of 20 ms frames) on both sides: the clips are cropped at the first mark, which costs a
decoder trained with noise before the text its first character.

Scoring: CER = Levenshtein(reference, hypothesis) / reference characters, both normalised to our 42-character
alphabet (prosigns <BT> etc. and = + ( & - removed, spaces collapsed); first-character errors; groups by pack
(the Parquet file's prefix), SNR (the dataset's, referenced to 250 Hz; ours elsewhere is 500 Hz, about 3 dB lower
for white noise) and speed; callsigns copied exactly and wrong call-shaped strings (busted or invented).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # before numpy: keep BLAS off the
    os.environ.setdefault(_v, "2")                                         # training's simulator cores

import argparse
import collections
import glob
import io
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import decode_wav as dw  # noqa: E402
from subnoise.config import CHARS  # noqa: E402
from subnoise.eval.decoder import over_mag, WIDE, Decoder  # noqa: E402
from subnoise.eval.score import lev  # noqa: E402
from subnoise.eval.stitch import StitchCfg  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

DATA = Path("/mnt/data/subnoise/cw-morse1/clips")
OK = set(CHARS)
DEFAULT_MODELS = ["e04=onnx:ref/deepcw-engine/model_narrow.onnx", "run5a=checkpoints/run5a/best.pt",
                  "run7=checkpoints/run7/best.pt", "run8=checkpoints/run8/best.pt", "run9b=checkpoints/run9b/best.pt",
                  "run12=checkpoints/run12/best.pt"]


PROSIGN_TOKENS = {"+": "AR", "=": "BT"}         # decoders' own prosign tokens (CWformer, DeepFist), as letters


def norm_prosigns(s: str) -> str:
    """norm with prosigns kept as their letters: reference tags (<AR>, <BT>, ...) and decoders' tokens ('+' = AR,
    '=' = BT, <SK> ...) become letter pairs, in place (as DeepCW prints them; the training labels since 27 Dec)."""
    s = re.sub(r"<([A-Za-z]+)>", lambda m: m.group(1), (s or "").upper())
    for k, v in PROSIGN_TOKENS.items():
        s = s.replace(k, v)
    return " ".join("".join(ch for ch in s if ch in OK).split())


def norm(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", (s or "").upper())
    return " ".join("".join(ch for ch in s if ch in OK).split())


def train_recordings() -> set:
    """Recordings that have clips in the train split (validation shares some: those clips are not independent of
    training). Cached in DATA/train_recordings.txt."""
    cache = DATA / "train_recordings.txt"
    if cache.exists():
        return set(cache.read_text().splitlines())
    import pyarrow.parquet as pq
    recs = set()
    for f in sorted(glob.glob(str(DATA / "train" / "*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=["recording"]):
            recs.update(r for r in b.column(0).to_pylist() if r)
    try:
        cache.write_text("\n".join(sorted(recs)) + "\n")
    except OSError:
        pass
    return recs


def clips(split: str, limit: int | None, stride: int = 1, exclude_train: bool = False):
    import pyarrow.parquet as pq
    skip = train_recordings() if exclude_train else set()
    cols = ["clip_id", "source_id", "recording", "text", "verified", "wav_bytes", "snr_250hz_db", "character_wpm",
            "tone_hz"]
    n = k = 0
    for f in sorted(glob.glob(str(DATA / split / "*.parquet"))):
        pack = Path(f).name.split("__")[0]
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64, columns=cols):
            for r in batch.to_pylist():
                if not r["verified"] or not norm(r["text"]) or r["recording"] in skip:
                    continue
                k += 1
                if (k - 1) % stride:
                    continue
                r["pack"] = pack
                yield r
                n += 1
                if limit and n >= limit:
                    return


def read_wav(b: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(b)) as w:
        fs, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, ch)[:, 0], fs


def pad_noise(x: np.ndarray, fs: int, seconds: float, seed: int, shaped: bool = False) -> np.ndarray:
    """seconds of noise on both sides: white at the level of the clip's quietest 20 % of 20 ms frames, or (shaped)
    with that noise's spectrum (prep_real_clips.shaped_noise: the receiver filter continues across the edges; white
    padding is much quieter near the tone than the clip's own filtered noise and marks the clip's start)."""
    if seconds <= 0:
        return x
    if shaped:
        from prep_real_clips import shaped_noise
        rng = np.random.default_rng(seed)
        n = int(seconds * fs)
        return np.concatenate([shaped_noise(x, n, rng), x, shaped_noise(x, n, rng)]).astype(np.float32)
    fr = x[: len(x) // (fs // 50) * (fs // 50)].reshape(-1, fs // 50)
    lvl = float(np.sqrt(np.percentile((fr ** 2).mean(1), 20))) if len(fr) else 1e-3
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    return np.concatenate([rng.normal(0, lvl, n), x, rng.normal(0, lvl, n)]).astype(np.float32)


def tune(x: np.ndarray, fs: int, tone, how: str = "peak", off_hz: float = 40.0) -> float:
    """The frequency the front end centres on: the clip's strongest peak in 400-1000 Hz (peak: as every run before
    27 Dec), or the labelled station's tone (label: when the peak is more than off_hz away from it, the peak is
    another signal; a skimmer gives each signal its own channel). label falls back to the peak without a tone."""
    pk = dw.spectrum_peaks(x, fs, 400, 1000, 1)
    peak = pk[0][0] if pk else 700.0
    if how == "label" and tone and 300.0 <= tone <= 1200.0 and abs(peak - tone) > off_hz:
        return float(tone)
    return peak


def load_models(specs):
    """name=checkpoint.pt[@gate=G,cgate=C,wgate=W,wctx=S,spb=B,blb=B,silence,sil=S,release,kernel,onepass,int8,attn8,beam=W,gram=PATH,q8,q8a,q8m,q8v=V,cuda] | name=onnx:narrow.onnx (our tile decoder) |
    name=kernel:blob (a window-kernel blob, e04's: the C kernel) | name=deepcw:model.onnx[:mode][:L,G,S] (an external
    adapter, subnoise.eval.external: it reads the raw clip audio its own way). Option kernel: the model step in C
    (subnoise.eval.kernel_decoder: window kernel for e04-shaped models, streaming kernel for stream-ready ones)."""
    from subnoise.eval.external import make
    out = {}
    for s in specs:
        name, path = s.split("=", 1)
        if path.startswith(("deepcw:", "deepcwapp:", "cwformer:", "deepfist:", "morseformer:", "cwnet:", "encse:", "gocw:", "takahashi:", "local:")):
            out[name] = make(path)
            continue
        path, _, opts = path.partition("@")                  # @gate=0.5,silence (aux_heads models)
        kw = {}
        use_kernel = path.startswith("kernel:")
        onepass = False
        q8 = {}
        device = "cpu"
        for o in filter(None, opts.split(",")):
            if o == "kernel":
                use_kernel = True
            elif o == "onepass":         # stream-ready models: one pass over each clip, as a live streaming decoder
                onepass = True
            elif o in ("int8", "attn8"):  # streaming kernel: int8 matrix layers / int8 attention (in C)
                q8[o] = True
                use_kernel = True
            elif o.startswith("beam="):    # one-pass kernel: libdcwt's grammar beam of that width (docs/GRAMMAR_BEAM.md)
                q8["beam"] = int(o[5:])
                use_kernel = True
            elif o.startswith("gram="):    # ... and its grammar table (scripts/build_grammar.py)
                q8["grammar"] = o[5:]
                use_kernel = True
            elif o.startswith("q8v="):     # a named int8 variant (subnoise/quant.e04_variant_, scripts/quant_scan.py)
                q8["emul"] = o
            elif o in ("q8", "q8a", "q8m"):  # int8 emulation (subnoise/quant.py) of a PyTorch-decoded model, e.g. e04's ONNX:
                q8["emul"] = o                # q8 matrix layers W8A8, q8a + attention products, q8m = q8a with e04's
                                              # input projection and classifier float
            elif o == "cuda":            # the PyTorch decoder on the GPU (large models, e.g. a teacher on the replay)
                device = "cuda"
            elif o == "silence":
                kw["gap_rule"] = "silence"
            elif o == "release":         # the deployed decode (StitchCfg RELEASE: silence 0.7 s + bias + word gate)
                from subnoise.eval.stitch import RELEASE
                kw.update(RELEASE)
            elif o.startswith("sil="):   # the silence rule with this key-up threshold (s; default 0.7)
                kw["gap_rule"] = "silence"
                kw["silence_s"] = float(o[4:])
            elif o.startswith("gate="):
                kw["key_gate"] = float(o[5:])
            elif o.startswith("cgate="):
                kw["char_gate"] = float(o[6:])
            elif o.startswith("wgate="):
                kw["word_gate"] = float(o[6:])
            elif o.startswith("wctx="):
                kw["word_gate_ctx_s"] = float(o[5:])
            elif o.startswith("spb="):
                kw["space_bias"] = float(o[4:])
            elif o.startswith("blb="):
                kw["blank_bias"] = float(o[4:])
            else:
                raise ValueError(f"unknown model option {o!r}")
        if use_kernel and q8.get("emul"):
            raise ValueError("q8 / q8a emulate int8 in PyTorch: not with the C kernel (use int8 / attn8 there)")
        if use_kernel:
            from subnoise.eval.kernel_decoder import KernelDecoder
            if path.startswith("kernel:"):
                if onepass:
                    raise ValueError("onepass needs a stream-ready checkpoint, not a window-kernel blob")
                out[name] = KernelDecoder(blob=path[7:], stitch=StitchCfg(**kw), **q8)
            else:
                out[name] = KernelDecoder(dw.load_model(path, None).eval(), stitch=StitchCfg(**kw), onepass=onepass,
                                          **q8)
            continue
        m = dw.load_model(None, path[5:]) if path.startswith("onnx:") else dw.load_model(path, None)
        if q8.get("emul"):
            from subnoise.quant import quantize_model_
            from subnoise.quant import E04_Q8M_SKIP
            if q8["emul"].startswith("q8v="):
                import torch
                from subnoise.quant import e04_variant_
                cal = Path("runs/offair/e04int8_calib.pt")
                e04_variant_(m, q8["emul"][4:], torch.load(cal, weights_only=True) if cal.exists() else None)
            else:
                quantize_model_(m, 8, 0 if q8["emul"] == "q8" else 8, skip=E04_Q8M_SKIP if q8["emul"] == "q8m" else ())
        out[name] = Decoder(m.eval(), device=device, stitch=StitchCfg(**kw), stream=onepass)
    return out


def run(a):
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    decs = load_models(a.models)
    done = set()
    pred_path = Path(a.out) / "predictions.jsonl"
    # resume only into a run with the same settings (CODEX follow-up: clip ids alone mixed incompatible rows)
    conf = {"split": a.split, "pad": a.pad, "pad_noise": a.pad_noise, "models": list(a.models), "limit": a.limit,
            "stride": a.stride}
    if a.exclude_train_recordings:
        conf["exclude_train_recordings"] = True
    if a.time_scale != 1.0:
        conf["time_scale"] = a.time_scale
    if a.tune != "peak":                         # older runs (no key) tuned to the peak
        conf["tune"] = a.tune
    conf_path = Path(a.out) / "run_config.json"
    if pred_path.exists():
        if conf_path.exists() and json.loads(conf_path.read_text()) != conf:
            sys.exit(f"{a.out} holds a run with other settings ({conf_path}): use another --out")
        done = {json.loads(l)["clip_id"] for l in open(pred_path)}
    conf_path.write_text(json.dumps(conf, indent=1) + "\n")
    t0 = time.time()
    with open(pred_path, "a") as fo:
        for i, r in enumerate(clips(a.split, a.limit, a.stride, a.exclude_train_recordings)):
            if r["clip_id"] in done:
                continue
            x, fs = read_wav(r["wav_bytes"])
            x = pad_noise(x, fs, a.pad, i, shaped=a.pad_noise == "shaped")
            tone = r["tone_hz"]
            if a.time_scale != 1.0:                  # the samples read at fs * s: time / s, pitch * s
                fs = fs * a.time_scale
                tone = tone * a.time_scale if tone else tone
            pitch = tune(x, fs, tone, a.tune)
            y_t = dw.to_tile_rate(x, fs, pitch)
            z = stft_complex(y_t, WIDE)
            mag = np.abs(z).astype(np.float32)
            hyp = {}
            for name, d in decs.items():
                if isinstance(d, Decoder):
                    hyp[name] = "".join(t for _, t in d.decode_timed(z if d.wants_complex else (over_mag(y_t, d.short_win) if getattr(d, "short_win", 0) else mag)))
                else:
                    hyp[name] = d.decode(x, fs, pitch)
            fo.write(json.dumps({"clip_id": r["clip_id"], "pack": r["pack"], "recording": r["recording"],
                                 "snr": r["snr_250hz_db"], "wpm": r["character_wpm"], "tone": r["tone_hz"],
                                 "pitch": round(pitch, 1), "ref": r["text"], "hyp": hyp}) + "\n")
            if (i + 1) % 200 == 0:
                fo.flush()
                print(f"{i + 1} clips, {time.time() - t0:.0f} s", flush=True)
    summary(pred_path, Path(a.out) / "summary.md")


def summary(pred_path, out_md=None):
    rows = [json.loads(l) for l in open(pred_path)]
    models = list(rows[0]["hyp"]) if rows else []

    def bins(r):
        s = r["snr"]
        w = r["wpm"] or 0
        return {"all": "all", "pack": r["pack"],
                "snr": "SNR<10" if s is not None and s < 10 else "SNR10-20" if s is not None and s < 20 else "SNR>=20",
                "wpm": "<20 WPM" if w < 20 else "20-30 WPM" if w < 30 else ">=30 WPM"}
    tot = collections.defaultdict(lambda: [0, 0])
    first = collections.Counter()
    for r in rows:
        ref = norm(r["ref"])
        b = bins(r)
        for m in models:
            h = norm(r["hyp"][m])
            e = lev(ref, h)
            for k, v in b.items():
                t = tot[(k, v, m)]
                t[0] += len(ref)
                t[1] += e
            first[m] += int(not h or h[0] != ref[0])
    lines = [f"# Off-air CER, {len(rows)} clips ({pred_path})\n",
             "| group | chars | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    keys = sorted({(k, v) for k, v, _ in tot}, key=lambda kv: (["all", "snr", "wpm", "pack"].index(kv[0]), kv[1]))
    for k, v in keys:
        n = tot[(k, v, models[0])][0]
        lines.append(f"| {v} | {n} | " + " | ".join(f"{100 * tot[(k, v, m)][1] / max(1, tot[(k, v, m)][0]):.1f} %"
                                                   for m in models) + " |")
    lines.append("\nfirst character wrong or missing: " + ", ".join(f"{m} {100 * first[m] / max(1, len(rows)):.1f} %"
                                                                     for m in models))
    # callsigns (eval_falsetext.CALL_RE): recall = reference calls copied exactly; wrong = call-shaped strings in
    # the output that are not in the reference (busted or invented), per 100 reference calls
    call_re = re.compile(r"^(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,4}[A-Z]{1,4}"
                         r"(?:/[A-Z0-9]{1,4})?$")
    # copies: each reference occurrence matched at most once (a call sent twice and decoded once is 1 of 2);
    # distinct: the clip's distinct calls found at least once (CODEX follow-up: membership counting inflated it)
    n_ref, n_dist = 0, 0
    hit, dist, wrong = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        ref_c = collections.Counter(t for t in norm(r["ref"]).split() if call_re.match(t))
        n_ref += sum(ref_c.values())
        n_dist += len(ref_c)
        for m in models:
            hyp_c = collections.Counter(norm(r["hyp"][m]).split())
            hit[m] += sum(min(n, hyp_c[c]) for c, n in ref_c.items())
            dist[m] += sum(1 for c in ref_c if hyp_c[c])
            wrong[m] += sum(n for t, n in hyp_c.items() if call_re.match(t) and t not in ref_c)
    lines.append(f"\ncallsigns ({n_ref} occurrences, {n_dist} distinct per clip): copies matched / distinct found / "
                 "wrong call-shaped strings per 100 occurrences: " +
                 ", ".join(f"{m} {100 * hit[m] / max(1, n_ref):.1f} % / {100 * dist[m] / max(1, n_dist):.1f} % / "
                           f"{100 * wrong[m] / max(1, n_ref):.1f}" for m in models))
    text = "\n".join(lines)
    print(text)
    if out_md:
        Path(out_md).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="test", choices=("test", "validation", "train", "guard", "original_holdout"))
    ap.add_argument("--pad", type=float, default=0.0, help="seconds of the clip's own noise on both sides")
    ap.add_argument("--pad-noise", choices=("white", "shaped"), default="white",
                    help="padding noise: white at the clip's noise level, or shaped like the clip's own noise")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="name=checkpoint.pt or name=onnx:path")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1, help="every Nth verified clip (a deterministic subsample)")
    ap.add_argument("--exclude-train-recordings", action="store_true",
                    help="skip clips of recordings that also have train clips (validation: 2 of 15 recordings, 3,281 "
                         "of 5,198 clips; what remains is independent of training like the test split)")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="read each clip's samples at fs x this (time compressed by it, pitch raised by it): 16/15 = "
                         "1.0667 is IonoSpotter's 16 ms channelizer hop fed to a model trained on 15 ms frames")
    ap.add_argument("--tune", choices=("peak", "label"), default="peak",
                    help="front-end frequency: the strongest peak (default, as before) or the labelled tone where the "
                         "peak is > 40 Hz off it (another signal: 2.8 %% of test clips, ~40 %% of padded errors)")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="runs/offair/test_cut")
    ap.add_argument("--summary", help="only summarise an existing predictions.jsonl")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    else:
        run(a)


if __name__ == "__main__":
    main()
