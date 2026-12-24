"""Train the narrow conformer CW decoder with CTC on on-the-fly simulated HF audio."""
import argparse
import os

# One BLAS/FFT thread per DataLoader worker - simulator parallelism comes from processes.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subnoise.config import BLANK_INDEX, FeatureConfig, ModelConfig  # noqa: E402
from subnoise.data import SyntheticCW, collate, make_fixed_set  # noqa: E402
from subnoise.decode import cer, greedy_decode  # noqa: E402
from subnoise.model import NarrowConformer  # noqa: E402
from subnoise.config import CHARS  # noqa: E402
from subnoise.eval.quick import QuickBench  # noqa: E402


def evaluate(model, val, device, bs=64):
    model.eval()
    by_snr: dict[int, list[float]] = {}
    tot_e = tot_n = 0
    with torch.no_grad():
        for i in range(0, len(val), bs):
            chunk = val[i:i + bs]
            x = torch.stack([c[0] for c in chunk]).to(device)
            lp = model(x).float().cpu().numpy()
            for (f, t, snr), l in zip(chunk, lp):
                ref = "".join(CHARS[j] for j in t.tolist())
                hyp = greedy_decode(l)
                c = cer(hyp, ref) if ref else float(len(hyp) > 0)
                tot_e += c * max(len(ref), 1)
                tot_n += max(len(ref), 1)
                key = int(math.floor(snr / 10) * 10) if not math.isnan(snr) else 999
                by_snr.setdefault(key, []).append(c)
    model.train()
    return tot_e / max(tot_n, 1), {k: float(np.mean(v)) for k, v in sorted(by_snr.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    # leave the main thread a core: it issues thousands of small kernels a step
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--n-ant", type=int, default=1)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--curriculum-steps", type=int, default=20_000, help="ramp difficulty 0.2 -> 1")
    ap.add_argument("--val-size", type=int, default=512)
    ap.add_argument("--quick-overs", type=int, default=8, help="overs a point of the in-loop quick bench")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--out", default="checkpoints/narrow")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from-onnx", default=None, help="start from deepcw model_narrow.onnx weights")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-compile", action="store_true", help="eager mode (torch.compile is the default)")
    ap.add_argument("--ln-fp32", action="store_true",
                    help="LayerNorm in fp32 under autocast (default: bf16, +7 %% speed; eval/export stay fp32)")
    ap.add_argument("--dropout", type=float, default=None, help="model dropout (default: ModelConfig's 0.1)")
    ap.add_argument("--d-model", type=int, default=None, help="model width (default 64, DeepCW narrow)")
    ap.add_argument("--ff-dim", type=int, default=None, help="feed-forward width (default 128)")
    ap.add_argument("--heads", type=int, default=None, help="attention heads (default 4)")
    ap.add_argument("--sim", default="cpp", choices=["cpp", "py"],
                    help="cpp: the C++ simulator on threads (csim/, build with csim/build.sh); py: the Python "
                         "reference simulator in DataLoader processes")
    ap.add_argument("--depth", type=int, default=16, help="--sim cpp: batches rendered ahead")
    ap.add_argument("--aux-key", type=float, default=0.0, help="weight of the key-down share head's BCE (0: off)")
    ap.add_argument("--aux-snr", type=float, default=0.0, help="weight of the instantaneous-SNR head's loss (0: off)")
    ap.add_argument("--aux-weighting", default="snr", choices=["snr", "none"],
                    help="snr: the key loss per frame ramps from 0 at --aux-snr-lo to 1 at --aux-snr-hi (instantaneous "
                         "SNR500; frames without a target weigh 1); none: every frame weighs 1")
    ap.add_argument("--aux-snr-lo", type=float, default=-10.0)
    ap.add_argument("--aux-snr-hi", type=float, default=-4.0)
    ap.add_argument("--input-norm", choices=("window", "running"), default="window",
                    help="input normalisation: per window (DeepCW) or running 3 s + a gain channel (track B, B1)")
    ap.add_argument("--frontend-norm", choices=("group", "batch"), default="group",
                    help="front-end norm: GroupNorm over the window (DeepCW) or BatchNorm (per frame; streaming)")
    ap.add_argument("--pos-enc", choices=("abs", "none", "rel"), default="abs",
                    help="absolute sinusoidal (DeepCW), none, or a learned relative bias per head")
    ap.add_argument("--edge-taper-s", type=float, default=0.0,
                    help="> 0: learned start/end vectors at the stream's real edges, tapered to 0 over this time")
    ap.add_argument("--attn-band", type=float, nargs=2, default=None, metavar=("LEFT_S", "RIGHT_S"),
                    help="banded attention: each frame sees LEFT_S back and RIGHT_S ahead (per layer)")
    ap.add_argument("--input-repr", choices=("mag", "logpolar", "linear"), default="mag",
                    help="coherent input (track B, window norm): magnitudes only (DeepCW), or with the phase as "
                         "log-polar (C1) or linear (Re, Im) channels")
    ap.add_argument("--coh-bank", type=int, default=0,
                    help="> 0: learned coherent integrators (C2, implies --input-repr linear): this many complex "
                         "FIRs along time, log1p|.| as input channels")
    ap.add_argument("--edge-prob", type=float, default=0.0,
                    help="share of training scenes cut tight at an edge: the target's first mark right at the window's "
                         "start, or its last mark right at the end (half each); real off-air clips are cut so")
    ap.add_argument("--phase-prob", type=float, default=0.0,
                    help="share of training scenes whose target has phase impairments (keyed oscillator, "
                         "oscillator wander, a frequency step): robustness of the coherent input")
    ap.add_argument("--short-prob", type=float, default=0.0,
                    help="share of training scenes whose target sends one short message (1-3 exchange pieces) "
                         "placed anywhere in the clip, with noise around it")
    ap.add_argument("--pauses-prob", type=float, default=0.0,
                    help="share of training scenes whose target pauses 1-6 s at 10-40 %% of its word gaps (one space)")
    ap.add_argument("--agc-prob", type=float, default=0.0,
                    help="share of training scenes whose receiver has an AGC (0: a steady IQ stream at constant gain)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    use_aux = args.aux_key > 0 or args.aux_snr > 0
    if use_aux and args.sim != "cpp":
        sys.exit("--aux-key / --aux-snr need the per-frame truth of --sim cpp")
    if args.coh_bank > 0:
        args.input_repr = "linear"
    per = (2 if args.input_norm == "running" else 1) + (2 if args.input_repr != "mag" else 0)
    cfg = ModelConfig(in_channels=args.n_ant * per, aux_heads=use_aux, input_norm=args.input_norm,
                      input_repr=args.input_repr, coh_bank=args.coh_bank)
    feature = FeatureConfig(normalization=args.input_norm, input_repr=args.input_repr)
    for k, v in (("dropout", args.dropout), ("d_model", args.d_model), ("ff_dim", args.ff_dim), ("n_heads", args.heads)):
        if v is not None:
            setattr(cfg, k, v)
    ofps = feature.sample_rate / feature.hop_length / cfg.output_time_stride   # output frames per second
    cfg.frontend_norm, cfg.pos_enc = args.frontend_norm, args.pos_enc
    cfg.edge_taper = round(args.edge_taper_s * ofps)
    if args.attn_band:
        cfg.attn_left, cfg.attn_right = (max(1, round(v * ofps)) for v in args.attn_band)
    if args.init_from_onnx:
        from subnoise.onnx_io import load_reference_onnx
        model = load_reference_onnx(args.init_from_onnx)
        for m in model.modules():  # re-enable dropout
            if isinstance(m, (torch.nn.Dropout,)):
                m.p = cfg.dropout
            if isinstance(m, torch.nn.MultiheadAttention):
                m.dropout = cfg.dropout
    else:
        model = NarrowConformer(cfg)
    model.to(device)
    if device == "cuda" and not args.ln_fp32:
        from subnoise.model import use_bf16_layernorm
        use_bf16_layernorm(model)
    print(f"params {sum(p.numel() for p in model.parameters()):,}  device {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98),
                            fused=device == "cuda")
    # The training step runs a compiled handle (LayerNorm, residual and activation kernels fused; shapes are
    # fixed: batch x duration); evaluation runs `model` itself, whose window lengths vary. Both share the
    # parameters, and checkpoints save `model`'s state dict (no _orig_mod. prefix).
    train_fwd = model if args.no_compile or device != "cuda" else torch.compile(model)
    # flash attention first: with 4 heads of 16, PyTorch's default pick (memory-efficient) is 14 % slower
    attn_backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]

    def lr_at(s):
        if s < args.warmup:
            return args.lr * s / args.warmup
        p = (s - args.warmup) / max(args.steps - args.warmup, 1)
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    print("building validation sets ...")
    # the training distribution at full difficulty (how well it fits), and the quick bench (cw_bench
    # conditions, payload CER: what is selected on)
    val = make_fixed_set(args.val_size, seed=12345, duration_s=args.duration, n_ant=args.n_ant, difficulty=1.0,
                         feature=feature)
    quick = QuickBench(overs=args.quick_overs)

    if args.sim == "cpp":
        from subnoise import sim_cpp
        if not sim_cpp.available():
            sys.exit("--sim cpp: subnoise._csim is not built (csim/build.sh)")
        ds = loader = sim_cpp.CppStream(seed=args.seed + step, batch=args.batch, threads=args.workers,
                                        depth=args.depth, duration_s=args.duration, n_ant=args.n_ant,
                                        difficulty=0.2, pin_memory=device == "cuda", p_agc=args.agc_prob,
                                        p_pauses=args.pauses_prob, feat_norm=args.input_norm,
                                        p_short=args.short_prob, feat_repr=args.input_repr,
                                        p_phase=args.phase_prob, p_edge=args.edge_prob)
        print("C++ simulator, impairments:", " ".join(sim_cpp.rendered_impairments()))
    else:
        ds = SyntheticCW(seed=args.seed + step, duration_s=args.duration, n_ant=args.n_ant, difficulty=0.2,
                         p_agc=args.agc_prob, p_pauses=args.pauses_prob, feature=feature,
                         p_short=args.short_prob, p_phase=args.phase_prob, p_edge=args.edge_prob)
        loader = DataLoader(ds, worker_init_fn=lambda _: torch.set_num_threads(1), batch_size=args.batch,
                            num_workers=args.workers, collate_fn=collate,
                            persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                            pin_memory=device == "cuda")
    ctc = torch.nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    scaler = torch.amp.GradScaler(enabled=args.amp == "fp16")

    model.train()
    t0, seen, loss_ema, aux_ema = time.time(), 0, None, None
    best = float("inf")
    for batch in loader:
        if step >= args.steps:
            break
        feats, targets, tlen, snr = batch[:4]
        ds.difficulty = min(1.0, 0.2 + 0.8 * step / max(args.curriculum_steps, 1))
        feats = feats.to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"), \
                sdpa_kernel(attn_backends):
            if use_aux:
                lp, key_logit, snr_pred = train_fwd(feats, return_aux=True)
            else:
                lp = train_fwd(feats)
        lp = lp.float().transpose(0, 1)  # [T, B, C]
        in_len = torch.full((lp.shape[1],), lp.shape[0], dtype=torch.long)
        loss = ctc(lp, targets, in_len, tlen)
        loss_ctc = loss.detach()
        if use_aux:
            key_t = batch[4].to(device, non_blocking=True)
            snr_t = batch[5].to(device, non_blocking=True)
            has = torch.isfinite(snr_t)
            if args.aux_weighting == "snr":
                w = torch.where(has, ((snr_t - args.aux_snr_lo) / (args.aux_snr_hi - args.aux_snr_lo)).clamp(0, 1),
                                torch.ones_like(snr_t))
            else:
                w = torch.ones_like(key_t)
            if args.aux_key > 0:
                bce = F.binary_cross_entropy_with_logits(key_logit.float(), key_t, reduction="none")
                loss_key = (bce * w).sum() / w.sum().clamp(min=1.0)
                loss = loss + args.aux_key * loss_key
            if args.aux_snr > 0 and has.any():
                tgt = (snr_t.clamp(-30, 50) / 10.0)[has]
                loss_snr = F.smooth_l1_loss(snr_pred.float()[has], tgt)
                loss = loss + args.aux_snr * loss_snr
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        seen += feats.shape[0]
        loss_ema = loss.item() if loss_ema is None else 0.98 * loss_ema + 0.02 * loss.item()
        if use_aux:
            parts = {"ctc": loss_ctc.item()}
            if args.aux_key > 0:
                parts["key"] = loss_key.item()
            if args.aux_snr > 0 and has.any():
                parts["snr"] = loss_snr.item()
            aux_ema = {k: v if aux_ema is None or k not in aux_ema else 0.98 * aux_ema[k] + 0.02 * v
                       for k, v in parts.items()}
        if step % 100 == 0:
            dt = time.time() - t0
            aux_s = ("  " + " ".join(f"{k} {v:.3f}" for k, v in aux_ema.items())) if use_aux and aux_ema else ""
            print(f"step {step} loss {loss_ema:.3f}{aux_s} diff {ds.difficulty:.2f} lr {lr_at(step):.2e} "
                  f"{seen / dt:.0f} samples/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            c, by = evaluate(model, val, device)
            print(f"[eval] step {step} train-dist CER {c * 100:.2f}%  by SNR500 (10 dB bins): " +
                  " ".join(f"{k}:{v * 100:.1f}" for k, v in by.items()), flush=True)
            q = quick(model, device)
            model.train()
            print(f"[quick] step {step} mean CER {q['mean'] * 100:.2f}%  " +
                  "  ".join(f"{k}:{v * 100:.1f}" for k, v in q.items() if k != "mean"), flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": vars(cfg),
                  "quick": q}
            torch.save(ck, out / "last.pt")
            if q["mean"] < best:
                best = q["mean"]
                torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    main()
