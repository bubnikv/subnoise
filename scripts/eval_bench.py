"""Run a narrow model over the cw_bench condition grid and compare with the baseline CSV.

    python scripts/eval_bench.py --onnx ref/deepcw-engine/model_narrow.onnx --name e04 --groups speed fading
    python scripts/eval_bench.py --ckpt checkpoints/narrow/best.pt --name run1

Writes runs/eval/<name>.csv (group, condition, snr500_db, payload_chars, payload_errors: the baseline's
format; plus full_errors, the strict whole-over Levenshtein that also counts false text) and prints SNR500 at payload CER 10 % / 3 % and the top-SNR floor, against the baseline's
dcw2n (e04 narrow in SDRIAK's pipeline) and v3.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import collections
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from subnoise.eval.conditions import ALL_GROUPS_EXTRA, GROUPS, conditions  # noqa: E402
from subnoise.eval.decoder import WIDE, Decoder, Stitch  # noqa: E402
from subnoise.eval.stitch import StitchCfg  # noqa: E402
from subnoise.eval.overs import render_over, snr500_amplitude  # noqa: E402
from subnoise.eval.score import crossing, full_errors, payload_errors  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

BASELINE = ROOT / "engine/experiments/cw_bench/baselines/deepcw_vs_v3_points.csv"
CONDS = conditions()
SEED_BASE = 0     # --seed-base (set before the pool forks)
SHORT_WIN = 0     # a multi-resolution model's short window (set before the pool forks): [T, 22] bins


def render_job(job):
    ci, seed = job
    seed += SEED_BASE
    ov = render_over(CONDS[ci], seed)
    g = None
    if ov.gain is not None:                         # per STFT frame (frame m is centred on sample 48 m)
        g = ov.gain[:, ::WIDE.hop_length]
    S, N = stft_complex(ov.signal, WIDE), stft_complex(ov.noise, WIDE)
    if SHORT_WIN:                                   # + the short window's bins (linear too: mixed the same way)
        from dataclasses import replace
        sw = replace(WIDE, win_length=SHORT_WIN)
        S = np.concatenate([S, stft_complex(ov.signal, sw)], -1)
        N = np.concatenate([N, stft_complex(ov.noise, sw)], -1)
    return ci, seed, S, N, ov.payload, ov.ref, (g[:, :S.shape[-2]] if g is not None else None)


_DEC = None   # --decode-workers: the kernel decoder, inherited by the forked decoding workers


def _decode_chunk(job):
    mags, fixed = job
    return _DEC.decode_many(mags, fixed)


def decode_split(dec, dpool, workers, mags, fixed):
    """dec.decode_many(mags, fixed), in chunks over a forked pool whose workers inherited _DEC = dec (in order)."""
    if dpool is None:
        return dec.decode_many(mags, fixed)
    n = -(-len(mags) // (4 * workers))
    return [h for part in dpool.map(_decode_chunk, [(mags[i:i + n], fixed[i:i + n]) for i in range(0, len(mags), n)])
            for h in part]


def combine(z, g, how):
    """Diversity overs [n_ant, T, 11] -> one [T, 11] for a one-antenna model."""
    if z.ndim == 2:
        return z
    if how == "ant0":
        return z[0]
    if how == "power":                              # non-coherent: the magnitude of the summed power
        return np.sqrt((np.abs(z) ** 2).sum(0)).astype(np.float32)
    w = np.conj(g) / np.sqrt((np.abs(g) ** 2).sum(0, keepdims=True) + 1e-12)     # oracle MRC, unit noise gain
    return (w[:, :, None] * z).sum(0).astype(np.complex64)


def load_model(a):
    import torch
    if a.onnx:
        from subnoise.onnx_io import load_reference_onnx
        m = load_reference_onnx(a.onnx, emulate_qdq=True)
        if a.q8:                                # int8 emulation (subnoise/quant.py): 1 matrix layers, 2 + attention
            from subnoise.quant import quantize_model_
            from subnoise.quant import E04_Q8M_SKIP
            quantize_model_(m, 8, 8 if a.q8 >= 2 else 0, skip=E04_Q8M_SKIP if a.q8 == 3 else ())
        return m
    from subnoise.config import ModelConfig
    from subnoise.model import NarrowConformer
    ck = torch.load(a.ckpt, map_location="cpu")
    m = NarrowConformer(ModelConfig(**{k: v for k, v in ck.get("cfg", {}).items() if k in ModelConfig.__dataclass_fields__}))
    m.load_state_dict(ck["model"])
    return m


def baseline_points():
    pts = collections.defaultdict(list)
    with open(BASELINE) as f:
        for r in csv.DictReader(f):
            if r["snr500_db"]:
                pts[(r["decoder"], r["group"], r["condition"])].append(
                    (float(r["snr500_db"]), int(r["payload_errors"]) / int(r["payload_chars"])))
    return pts


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx")
    src.add_argument("--ckpt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS + ALL_GROUPS_EXTRA)
    ap.add_argument("--combine", choices=("ant0", "power", "oracle"), default="ant0",
                    help="diversity overs: antenna 1 only, the power sum (non-coherent), or the oracle maximal-ratio "
                         "combining with the true channel gains (the ceiling of coherent combining)")
    ap.add_argument("--overs", type=int, default=30, help="overs a point (scaled per group as compare.py)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--stitch", type=float, nargs=3, default=(1.0, 2.0, 3.0), metavar=("L", "G", "S"),
                    help="left context, freeze guard, step (s); e04's stitcher unless --splice")
    ap.add_argument("--splice", action="store_true", help="the plain splice instead of e04's stitcher")
    ap.add_argument("--gap-rule", choices=("blank", "silence"), default="blank",
                    help="word gaps: e04's blank count (2.01 s) or key-up silence (models with the key-state head)")
    ap.add_argument("--silence-s", type=float, default=0.7, help="--gap-rule silence: key-up needed for a space")
    ap.add_argument("--seed-base", type=int, default=0, help="offset of the overs' seeds (other test overs)")
    ap.add_argument("--scramble-phase", action="store_true",
                    help="each STFT frame times a random phase: destroys the phase between frames, keeps magnitudes "
                         "(a no-op for magnitude models; shows whether a coherent model uses the phase)")
    ap.add_argument("--word-gate", type=float, default=0.0,
                    help="stitcher word gate: drop a word unless one of its characters reaches this posterior")
    ap.add_argument("--word-gate-ctx", type=float, default=0.0,
                    help="word gate: keep an unconfident word within this many seconds of a confident character")
    ap.add_argument("--space-bias", type=float, default=0.0, help="decode-time calibration (StitchCfg space_bias)")
    ap.add_argument("--blank-bias", type=float, default=0.0, help="decode-time calibration (StitchCfg blank_bias)")
    ap.add_argument("--kernel", action="store_true",
                    help="the model step in C (subnoise.eval.kernel_decoder; e04-shaped or stream-ready models)")
    ap.add_argument("--q8", type=int, default=0, choices=(0, 1, 2, 3),
                    help="--onnx: int8 emulation (subnoise/quant.py): 1 matrix layers W8A8, 2 also the attention products, "
                         "3 = 2 with e04's input projection and classifier float (q8m)")
    ap.add_argument("--kernel-blob", default=None, help="a window-kernel blob (e04's) instead of --ckpt / --onnx")
    ap.add_argument("--stream", action="store_true",
                    help="no windows: each over as one stream (stream-ready models; subnoise/streaming.py)")
    ap.add_argument("--decode-workers", type=int, default=0,
                    help="--kernel: decode in this many forked processes (0: in the main process). Same numbers; "
                         "keeps a bench beside training off the GPU without being slower")
    a = ap.parse_args()
    if a.decode_workers and not (a.kernel or a.kernel_blob):
        ap.error("--decode-workers needs --kernel or --kernel-blob (the PyTorch path decodes in batches)")
    global SEED_BASE, SHORT_WIN
    SEED_BASE = a.seed_base
    if a.ckpt and not a.onnx:
        import torch
        SHORT_WIN = int(torch.load(a.ckpt, map_location="cpu", weights_only=True).get("cfg", {}).get("short_win", 0) or 0)

    sel = [i for i, c in enumerate(CONDS) if c.group in a.groups]
    jobs = [(i, s) for i in sel for s in range(max(1, round(a.overs * CONDS[i].overs_scale)))]
    pool = mp.get_context("fork").Pool(a.workers)      # before torch touches CUDA
    if a.q8 and (a.kernel or a.kernel_blob or not a.onnx):
        raise SystemExit("--q8 is PyTorch int8 emulation of an --onnx model (not with --kernel / --kernel-blob)")
    if a.kernel or a.kernel_blob:
        from subnoise.eval.kernel_decoder import KernelDecoder
        sc = StitchCfg(*a.stitch, gap_rule=a.gap_rule, silence_s=a.silence_s, word_gate=a.word_gate,
                       word_gate_ctx_s=a.word_gate_ctx, space_bias=a.space_bias, blank_bias=a.blank_bias)
        dec = KernelDecoder(blob=a.kernel_blob, stitch=sc) if a.kernel_blob else KernelDecoder(load_model(a).eval(), stitch=sc)
    else:
        dec = Decoder(load_model(a), stitch=Stitch(*a.stitch) if a.splice else
                      StitchCfg(*a.stitch, gap_rule=a.gap_rule, silence_s=a.silence_s, word_gate=a.word_gate,
                                word_gate_ctx_s=a.word_gate_ctx, space_bias=a.space_bias, blank_bias=a.blank_bias),
                      stream=a.stream)
    dpool = None
    if a.decode_workers:
        global _DEC
        _DEC = dec
        dpool = mp.get_context("fork").Pool(a.decode_workers)

    def decode(mags, fixed):
        return decode_split(dec, dpool, a.decode_workers, mags, fixed)
    tot = collections.defaultdict(lambda: [0, 0, 0])   # (ci, snr) -> [payload chars, errors, full errors]
    t0 = time.time()
    pending = collections.defaultdict(list)
    left = collections.Counter(ci for ci, _ in jobs)
    for ci, seed, S, N, pay, ref, G in pool.imap_unordered(render_job, jobs, chunksize=2):
        pending[ci].append((S, N, pay, ref, G))
        left[ci] -= 1
        if left[ci]:
            continue
        c = CONDS[ci]
        mags, meta = [], []
        for n_ov, (S, N, pay, ref, G) in enumerate(pending.pop(ci)):
            rot = (np.exp(1j * np.random.default_rng([13000, ci, n_ov]).uniform(0, 2 * np.pi, (S.shape[-2], 1)))
                   .astype(np.complex64) if a.scramble_phase else None)
            for snr in c.snrs:
                z = (snr500_amplitude(snr) * S + N).astype(np.complex64)
                if rot is not None:
                    z = z * rot
                z = combine(z, G, a.combine)
                if not np.iscomplexobj(z) and dec.wants_complex:
                    raise SystemExit("--combine power gives magnitudes: not for a coherent model")
                mags.append(z if dec.wants_complex else np.abs(z).astype(np.float32))
                meta.append((snr, pay, ref))
        for hyp, (snr, pay, ref) in zip(decode(mags, [c.fixed_bin] * len(mags)), meta):
            t = tot[(ci, snr)]
            t[0] += len(pay)
            t[1] += payload_errors(pay, hyp)
            t[2] += full_errors(ref, hyp)
        print(f"  {c.group}/{c.label}: done ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    pool.close()
    if dpool is not None:
        dpool.close()

    out = ROOT / "runs/eval" / f"{a.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "condition", "decoder", "snr500_db", "payload_chars", "payload_errors", "full_errors"])
        for (ci, snr), (n, e, fe) in sorted(tot.items()):
            w.writerow([CONDS[ci].group, CONDS[ci].label, a.name, snr, n, e, fe])
    print(f"wrote {out}")

    base = baseline_points()
    print(f"\nSNR500 (dB) at payload CER 10 % and 3 %; floor = CER at the top SNR. "
          f"{a.name}: {a.overs} overs a point, {'splice' if a.splice else 'e04 stitcher'} L/G/S {a.stitch}; "
          f"baseline: 300 (SDRIAK pipeline, e04 stitcher L/G/S 1/2/3)")
    print(f"  {'condition':34s} {a.name + ' 10%':>9s} {'dcw2n':>6s} {'Δ':>5s} {'v3':>6s} | "
          f"{a.name + ' 3%':>8s} {'dcw2n':>6s} {'Δ':>5s} | {'floor':>6s} {'dcw2n':>6s}")
    group = None
    for ci in sel:
        c = CONDS[ci]
        if c.group != group:
            group = c.group
            print(f"  [{group}]")
        ours = [(s, tot[(ci, s)][1] / tot[(ci, s)][0]) for s in c.snrs]
        b = base.get(("dcw2n", c.group, c.label), [])
        v = base.get(("v3", c.group, c.label), [])
        x10, b10, v10 = crossing(ours, 0.10), crossing(b, 0.10), crossing(v, 0.10)
        x3, b3 = crossing(ours, 0.03), crossing(b, 0.03)
        fl, bfl = ours[-1][1], (sorted(b)[-1][1] if b else float("nan"))
        print(f"  {c.label:34s} {x10:9.1f} {b10:6.1f} {x10 - b10:+5.1f} {v10:6.1f} | {x3:8.1f} {b3:6.1f} "
              f"{x3 - b3:+5.1f} | {100 * fl:5.2f}% {100 * bfl:5.2f}%")


if __name__ == "__main__":
    main()
