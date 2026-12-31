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
from subnoise.kd import dense_kd_rows, sparse_kd_rows  # noqa: E402
from subnoise.partial_ctc import routed_ctc_loss  # noqa: E402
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
    ap.add_argument("--quick-decode", choices=("windowed", "onepass", "both"), default="windowed",
                    help="how the in-loop quick bench decodes (best.pt is chosen on it): windowed (default), onepass "
                         "(the live decoder; stream-ready models), both (chosen on onepass, windowed printed as [quickw])")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--out", default="checkpoints/narrow")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from-onnx", default=None, help="start from deepcw model_narrow.onnx weights")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.0,
                    help="> 0: also keep an exponential moving average of the weights with this decay per step (e.g. "
                         "0.9998: a horizon of ~5k steps), saved as ema.pt next to last.pt at every evaluation (training "
                         "itself unchanged; 0 = off, as before)")
    ap.add_argument("--no-compile", action="store_true", help="eager mode (torch.compile is the default)")
    ap.add_argument("--flex", action="store_true",
                    help="training step's attention through FlexAttention (band as a block mask, relative bias in "
                         "the kernel; same arithmetic, tests/test_flex_attention.py); evaluation keeps SDPA")
    ap.add_argument("--compile-mode", default=None, choices=("reduce-overhead", "max-autotune-no-cudagraphs"),
                    help="torch.compile mode (default: its default). reduce-overhead = CUDA graphs: fewer kernel "
                         "launches per step, same arithmetic; untested here yet")
    ap.add_argument("--teacher-compile", action="store_true",
                    help="the online --teacher through torch.compile (inference; default eager, as before)")
    ap.add_argument("--ln-fp32", action="store_true",
                    help="LayerNorm in fp32 under autocast (default: bf16, +7 %% speed; eval/export stay fp32)")
    ap.add_argument("--dropout", type=float, default=None, help="model dropout (default: ModelConfig's 0.1)")
    ap.add_argument("--d-model", type=int, default=None, help="model width (default 64, DeepCW narrow)")
    ap.add_argument("--ff-dim", type=int, default=None, help="feed-forward width (default 128)")
    ap.add_argument("--heads", type=int, default=None, help="attention heads (default 4)")
    ap.add_argument("--layers", type=int, default=None, help="encoder layers (default 3)")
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
    ap.add_argument("--encoder", choices=("conformer", "tcn", "gru"), default="conformer",
                    help="sequence encoder: conformer (DeepCW), tcn (depthwise-separable, dilations 1..2^(n-1)), gru")
    ap.add_argument("--layer-rates", default="", help="multirate conformer: per layer 1 or 2 (frame period in "
                                                       "output frames), e.g. 1,2,2,1 with --layers 4")
    ap.add_argument("--tcn-blocks", type=int, default=6)
    ap.add_argument("--tcn-kernel", type=int, default=5)
    ap.add_argument("--tcn-lookahead-s", type=float, default=0.0, help="--encoder tcn: total look-ahead (s)")
    ap.add_argument("--frontend-norm", choices=("group", "batch"), default="group",
                    help="front-end norm: GroupNorm over the window (DeepCW) or BatchNorm (per frame; streaming)")
    ap.add_argument("--pos-enc", choices=("abs", "none", "rel"), default="abs",
                    help="absolute sinusoidal (DeepCW), none, or a learned relative bias per head")
    ap.add_argument("--edge-taper-s", type=float, default=0.0,
                    help="> 0: learned start/end vectors at the stream's real edges, tapered to 0 over this time")
    ap.add_argument("--short-win-ms", type=float, default=0.0,
                    help="> 0: multi-resolution input, a second magnitude from a short Hann window (e.g. 40 ms) at the "
                         "same bins and hop, running-normalised on its own (one more channel); real data must carry it")
    ap.add_argument("--end-pad-s", type=float, default=0.0,
                    help="> 0: frames 'past the end' (log-magnitude 0, gain held) appended at every real stream end "
                         "in training and evaluation, their outputs dropped: an explicit end-of-stream cue")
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
    ap.add_argument("--noise-bed", default=None,
                    help="recorded noise beds .npy [n, duration * 3200] (scripts/ok1hra_noisebed.py): real band noise "
                         "in place of the white floor (C++ simulator only)")
    ap.add_argument("--noise-bed-prob", type=float, default=0.5, help="--noise-bed: share of scenes on a bed")
    ap.add_argument("--broad-text-prob", type=float, default=0.0,
                    help="share of scenes whose text comes from the broad generator (csim/src/text_broad.cpp: "
                         "structural call signs, ragchew, pile-ups, many contest exchanges, references, EN/DE/CZ "
                         "words, non-words; no station list); 0 = the scenes of earlier runs")
    ap.add_argument("--trunc-prob", type=float, default=0.0,
                    help="share of simulated scenes whose window cuts across the target's transmission anywhere "
                         "(implies --trunc-rule)")
    ap.add_argument("--trunc-rule", action="store_true",
                    help="truncation rule for the simulator's labels (C++ Scene::trunc_rule): characters with < 2 dits "
                         "of silence to the window edge are not labelled; the first / last word is 'truncated' with "
                         "< 5 dits; targets for --aux-trunc")
    ap.add_argument("--prosign-prob", type=float, default=0.0,
                    help="share of simulated messages with run-together prosigns (<AR> <BT> <SK> <KN> <BK> <AS>, rarely "
                         "<SN> <HH>), labelled as their letters; > 0 also gives the run-together targets (--aux-join)")
    ap.add_argument("--prosign-word-prob", type=float, default=0.2,
                    help="--prosign-prob: the share of words followed by a prosign in such a message (C++ simulator)")
    ap.add_argument("--fast-prob", type=float, default=0.0,
                    help="share of simulated targets sent at contest speed (log-uniform 24-45 WPM; C++ simulator)")
    ap.add_argument("--cochannel-prob", type=float, default=0.0,
                    help="share of simulated scenes given a co-channel station (8-40 Hz away, 6-20 dB weaker) besides "
                         "the impairment draw (C++ simulator)")
    ap.add_argument("--aux-join", type=float, default=0.0,
                    help="weight of the run-together head (one logit per frame at letter junctions: the next character "
                         "follows without a letter gap; BCE on the simulator's targets, real rows masked)")
    ap.add_argument("--aux-trunc", type=float, default=0.0,
                    help="weight of the word-completeness head (two logits per frame: first word truncated at its "
                         "start, last word at its end; BCE on the simulator's trunc_rule targets, real rows masked)")
    ap.add_argument("--short-prob", type=float, default=0.0,
                    help="share of training scenes whose target sends one short message (1-3 exchange pieces) "
                         "placed anywhere in the clip, with noise around it")
    ap.add_argument("--pauses-prob", type=float, default=0.0,
                    help="share of training scenes whose target pauses 1-6 s at 10-40 %% of its word gaps (one space)")
    ap.add_argument("--empty-prob", type=float, default=0.04,
                    help="share of scenes without a target (noise only, empty label); simulator default 0.04")
    ap.add_argument("--aux-elem", type=float, default=0.0,
                    help="weight of the element CTC head (dit, dah, letter and word gaps; training only; needs --aux-key)")
    ap.add_argument("--teacher", default=None, help="distillation: a checkpoint whose per-frame posteriors the model "
                                                    "also matches (same features and output rate)")
    ap.add_argument("--kd-data", default=None,
                    help="--teacher: windows (prep_real_clips / harvest shard format) mixed in WITHOUT their text: "
                         "learned from the teacher's posteriors only (unlabeled real air)")
    ap.add_argument("--kd-frac", type=float, default=0.25, help="--kd-data: share of each batch")
    ap.add_argument("--kd-mode", choices=("kl", "pseudo"), default="kl",
                    help="--kd-posteriors rows: kl = frame-level KL to the stored posteriors (copies the teacher's "
                         "emission timing); pseudo = CTC on the teacher's greedy transcript (alignment-free)")
    ap.add_argument("--pseudo-min-conf", type=float, default=0.8,
                    help="--kd-mode pseudo: a row trains only if its non-blank frames' mean teacher probability "
                         "reaches this")
    ap.add_argument("--kd-posteriors", default=None, metavar="TAG",
                    help="--kd-data: the teacher's precomputed top-k posteriors (scripts/kd_posteriors.py --tag TAG) "
                         "for those rows instead of an online teacher; --teacher then optional (online KD on the "
                         "other rows)")
    ap.add_argument("--kd-weight", type=float, default=1.0, help="--teacher: weight of the KL term")
    ap.add_argument("--kd-cache-write", default=None, metavar="DIR",
                    help="with --teacher: no student; run the data pipeline and the teacher, store its top-8 outputs "
                         "and key-down logits per step (subnoise/kd_cache.py); the simulator's curriculum is fixed "
                         "per batch index")
    ap.add_argument("--kd-cache", default=None, metavar="DIR",
                    help="distill from a --kd-cache-write cache instead of an online teacher (the same data "
                         "arguments; each step's batch is checked against the cache)")
    ap.add_argument("--kd-key", type=float, default=0.0,
                    help="--teacher: weight of a key-down distillation term on the rows without key-down truth "
                         "(real and unlabeled windows): BCE of the key head to the teacher's key-down probability")
    ap.add_argument("--kd-temp", type=float, default=2.0, help="--teacher: softmax temperature")
    ap.add_argument("--kd-skip-special", action="store_true",
                    help="--teacher (online): no distillation on simulated rows with a run-together prosign (a join "
                         "target 1) or a truncated first / last word (a truncation target 1): a teacher trained "
                         "without them would contradict their labels; CTC and the heads still train there")
    ap.add_argument("--farnsworth-prob", type=float, default=0.0,
                    help="share of scenes whose target sends Farnsworth (fast characters, stretched gaps; the whole "
                         "transmission or a share of whole words)")
    ap.add_argument("--init-ckpt", default=None,
                    help="fine-tune: start from this checkpoint's weights and model config (fresh optimiser and schedule)")
    ap.add_argument("--real-data", default=None, help="scripts/prep_real_clips.py output: real windows mixed in")
    ap.add_argument("--real-frac", type=float, default=0.25, help="--real-data: share of each batch that is real")
    ap.add_argument("--real-balance", type=float, default=0.0,
                    help="--real-data: draw windows with weight (windows of their recording) ** -B: 0 uniform (default), "
                         "0.5 square root (cw-morse1 train: effective recordings 8 -> 20), 1 equal per recording")
    ap.add_argument("--call-data", default=None,
                    help="shards whose rows may be call-only (kind 1): trained by partial CTC ([*] call [*])")
    ap.add_argument("--call-loss", choices=("contains", "partial"), default="contains",
                    help="loss of call-labelled rows: contains = -log P(output contains the call) (normalised; "
                         "subnoise/contains_ctc.py); partial = partial CTC (q7_m1a_calls: taught the model to print "
                         "only the call)")
    ap.add_argument("--pctc-edge-blanks", action="store_true",
                    help="partial CTC's first graph (blank states before / after the fragment; rewards blanks outside "
                         "it, see subnoise/partial_ctc.py): only to reproduce q7_m1a_calls")
    ap.add_argument("--call-frac", type=float, default=0.1, help="--call-data: share of each batch")
    ap.add_argument("--call-weight", type=float, default=1.0, help="weight of a call-only row (per character)")
    ap.add_argument("--wild-penalty", type=float, default=0.0, help="partial CTC: log-score per wildcard frame")
    ap.add_argument("--real-key", action="store_true",
                    help="--real-data: train the key-state head on the real windows' measured marks")
    ap.add_argument("--agc-prob", type=float, default=0.0,
                    help="share of training scenes whose receiver has an AGC (0: a steady IQ stream at constant gain)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    use_aux = args.aux_key > 0 or args.aux_snr > 0
    if args.aux_elem > 0 and not use_aux:
        sys.exit("--aux-elem needs --aux-key (the auxiliary heads)")
    if use_aux and args.sim != "cpp":
        sys.exit("--aux-key / --aux-snr need the per-frame truth of --sim cpp")
    if args.coh_bank > 0:
        args.input_repr = "linear"
    per = (2 if args.input_norm == "running" else 1) + (2 if args.input_repr != "mag" else 0) + \
        (1 if args.short_win_ms > 0 else 0)
    short_win = int(round(args.short_win_ms * 1e-3 * 3200))       # samples at the tile rate
    if short_win and args.input_norm != "running":
        sys.exit("--short-win-ms needs --input-norm running")
    if args.trunc_prob > 0:
        args.trunc_rule = True
    if args.aux_join > 0 and not (args.prosign_prob > 0 and use_aux):
        sys.exit("--aux-join needs --prosign-prob and the auxiliary heads (--aux-key)")
    if args.trunc_rule and args.sim != "cpp":
        sys.exit("--trunc-rule / --trunc-prob: the C++ simulator only (--sim cpp)")
    if args.kd_skip_special and not (args.teacher and (args.aux_trunc > 0 or args.aux_join > 0)):
        sys.exit("--kd-skip-special needs an online --teacher and --aux-trunc or --aux-join (their targets mark the rows)")
    if args.aux_trunc > 0 and not (args.trunc_rule and use_aux):
        sys.exit("--aux-trunc needs --trunc-rule (or --trunc-prob) and the auxiliary heads (--aux-key)")
    cfg = ModelConfig(in_channels=args.n_ant * per, aux_heads=use_aux, input_norm=args.input_norm,
                      input_repr=args.input_repr, coh_bank=args.coh_bank, elem_head=args.aux_elem > 0,
                      trunc_head=args.aux_trunc > 0, join_head=args.aux_join > 0)
    feature = FeatureConfig(normalization=args.input_norm, input_repr=args.input_repr, short_win=short_win)
    cfg.short_win = short_win
    for k, v in (("dropout", args.dropout), ("d_model", args.d_model), ("ff_dim", args.ff_dim), ("n_heads", args.heads), ("n_layers", args.layers)):
        if v is not None:
            setattr(cfg, k, v)
    ofps = feature.sample_rate / feature.hop_length / cfg.output_time_stride   # output frames per second
    cfg.frontend_norm, cfg.pos_enc = args.frontend_norm, args.pos_enc
    cfg.encoder, cfg.tcn_blocks, cfg.tcn_kernel = args.encoder, args.tcn_blocks, args.tcn_kernel
    cfg.layer_rates = args.layer_rates
    cfg.tcn_lookahead = round(args.tcn_lookahead_s * ofps)
    cfg.edge_taper = round(args.edge_taper_s * ofps)
    cfg.end_pad = 2 * round(args.end_pad_s * ofps)                 # input frames (two per output frame)
    if args.attn_band:
        cfg.attn_left, cfg.attn_right = (max(1, round(v * ofps)) for v in args.attn_band)
    if args.init_ckpt:
        ick = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ick["cfg"].items()
                             if k in ModelConfig.__dataclass_fields__})
        if use_aux and not cfg.aux_heads:
            sys.exit("--init-ckpt: the checkpoint has no auxiliary heads")
        # the simulators and features follow the command line: it must describe the checkpoint's input
        if (cfg.input_norm, cfg.input_repr, cfg.in_channels) != (args.input_norm, args.input_repr, args.n_ant * per):
            sys.exit(f"--init-ckpt: the checkpoint takes (norm, repr, channels) = {(cfg.input_norm, cfg.input_repr, cfg.in_channels)}; "
                     f"the command line gives {(args.input_norm, args.input_repr, args.n_ant * per)}: pass matching --input-norm / --input-repr / --n-ant")
        cfg.elem_head = cfg.elem_head or args.aux_elem > 0
        cfg.trunc_head = cfg.trunc_head or args.aux_trunc > 0
        cfg.join_head = cfg.join_head or args.aux_join > 0
        model = NarrowConformer(cfg)
        missing, unexpected = model.load_state_dict(ick["model"], strict=False)
        if unexpected or any(not k.startswith(("aux_elem", "aux_trunc", "aux_join")) for k in missing):
            sys.exit(f"--init-ckpt: state dict mismatch (missing {missing}, unexpected {unexpected})")
        print(f"fine-tuning from {args.init_ckpt} (step {ick.get('step')})")
    elif args.init_from_onnx:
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
    train_fwd = model if args.no_compile or device != "cuda" else torch.compile(model, mode=args.compile_mode)
    ema = None
    if args.ema > 0:    # fp32 shadow of every floating-point tensor of the state dict (parameters and BatchNorm statistics)
        sd = model.state_dict()
        ema_keys = [k for k, v in sd.items() if v.is_floating_point()]
        ema_src = [sd[k] for k in ema_keys]             # (state_dict tensors share the parameters' storage)
        ema = [v.detach().float().clone() for v in ema_src]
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

    if args.noise_bed and args.sim != "cpp":
        sys.exit("--noise-bed needs --sim cpp")
    if args.sim == "cpp":
        from subnoise import sim_cpp
        if not sim_cpp.available():
            sys.exit("--sim cpp: subnoise._csim is not built (csim/build.sh)")
        beds = np.load(args.noise_bed, mmap_mode="r") if args.noise_bed else None
        ds = loader = sim_cpp.CppStream(seed=args.seed + step, batch=args.batch, threads=args.workers,
                                        depth=args.depth, duration_s=args.duration, n_ant=args.n_ant,
                                        difficulty=0.2, pin_memory=device == "cuda", p_agc=args.agc_prob,
                                        p_pauses=args.pauses_prob, feat_norm=args.input_norm,
                                        p_short=args.short_prob, feat_repr=args.input_repr,
                                        p_phase=args.phase_prob, p_edge=args.edge_prob,
                                        p_farnsworth=args.farnsworth_prob, p_empty=args.empty_prob,
                                        p_broad=args.broad_text_prob, beds=beds, p_bed=args.noise_bed_prob if
                                        beds is not None else 0.0, p_trunc=args.trunc_prob,
                                        trunc_rule=args.trunc_rule, p_prosign=args.prosign_prob,
                                        short_win=feature.short_win, prosign_word=args.prosign_word_prob,
                                        p_fast=args.fast_prob, p_cochannel=args.cochannel_prob,
                                        curriculum_steps=args.curriculum_steps if (args.kd_cache_write or args.kd_cache)
                                        else 0)
        print("C++ simulator, impairments:", " ".join(sim_cpp.rendered_impairments()))
        if beds is not None:
            print(f"noise beds: {len(beds):,} from {args.noise_bed}, {args.noise_bed_prob:.0%} of the scenes")
    else:
        if args.prosign_word_prob != 0.2 or args.fast_prob or args.cochannel_prob:
            sys.exit("--prosign-word-prob / --fast-prob / --cochannel-prob: C++ simulator only")
        if args.broad_text_prob:
            sys.exit("--broad-text-prob: the C++ simulator only (--sim cpp)")
        ds = SyntheticCW(seed=args.seed + step, duration_s=args.duration, n_ant=args.n_ant, difficulty=0.2,
                         p_agc=args.agc_prob, p_pauses=args.pauses_prob, feature=feature,
                         p_short=args.short_prob, p_phase=args.phase_prob, p_edge=args.edge_prob,
                         p_farnsworth=args.farnsworth_prob)
        loader = DataLoader(ds, worker_init_fn=lambda _: torch.set_num_threads(1), batch_size=args.batch,
                            num_workers=args.workers, collate_fn=collate,
                            persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                            pin_memory=device == "cuda")
    pool, n_real, cpool, n_call, upool, n_unl = None, 0, None, 0, None, 0
    if args.kd_data:
        if not args.teacher and not args.kd_posteriors and not args.kd_cache:
            sys.exit("--kd-data needs --teacher, --kd-cache or --kd-posteriors (its rows have no text)")
        from subnoise.partial_ctc import UNLABELED
        from subnoise.real_data import RealPool, mix_batch
        upool = RealPool(args.kd_data, seed=args.seed + 2, as_kind=UNLABELED, posteriors=args.kd_posteriors)
        if upool.skipped:
            print(f"--kd-data: {upool.skipped} shards without posteriors {args.kd_posteriors} left out")
        try:
            upool.check(model.cfg if hasattr(model, "cfg") else cfg)
        except ValueError as e:
            sys.exit(f"--kd-data: {e}")
        n_unl = int(round(args.batch * args.kd_frac))
        print(f"unlabeled windows (distillation only): {len(upool):,} from {args.kd_data}; {n_unl} rows a batch")
        if n_unl + int(round(args.batch * args.real_frac if args.real_data else 0)) > args.batch:
            sys.exit("--kd-frac + --real-frac exceed the batch")
    if args.call_data:
        from subnoise.real_data import RealPool, mix_batch
        cpool = RealPool(args.call_data, seed=args.seed + 1)
        try:
            cpool.check(model.cfg if hasattr(model, "cfg") else cfg)
        except ValueError as e:
            sys.exit(f"--call-data: {e}")
        n_call = int(round(args.batch * args.call_frac))
        if n_call + n_unl + int(round(args.batch * args.real_frac if args.real_data else 0)) > args.batch:
            sys.exit("--call-frac + --real-frac exceed the batch")
        print(f"call-labelled windows: {len(cpool):,} ({int((cpool.kind == 1).sum()):,} call-only) from "
              f"{args.call_data}; {n_call} rows a batch, weight {args.call_weight}")
    if args.real_data:
        from subnoise.real_data import RealPool, mix_batch
        pool = RealPool(args.real_data, seed=args.seed, balance=args.real_balance)
        if pool.p is not None:
            print(f"real windows balanced over {pool.n_recordings} recordings (balance {args.real_balance}): "
                  f"effective {pool.eff_recordings:.1f}")
        try:
            pool.check(model.cfg if hasattr(model, "cfg") else cfg)
        except ValueError as e:
            sys.exit(f"--real-data: {e}")
        n_real = int(round(args.batch * args.real_frac))
        print(f"real windows: {len(pool):,} from {args.real_data}; {n_real} of {args.batch} rows a batch"
              f"{', key-state targets from marks' if args.real_key else ''}")
    teacher = None
    if args.teacher:
        tck = torch.load(args.teacher, map_location="cpu", weights_only=True)
        tcfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in tck["cfg"].items()
                              if k in ModelConfig.__dataclass_fields__})
        if (tcfg.input_norm, tcfg.in_channels, tcfg.input_repr) != (cfg.input_norm, cfg.in_channels, cfg.input_repr):
            sys.exit(f"--teacher reads other features ({tcfg.input_norm}, {tcfg.in_channels} channels, "
                     f"{tcfg.input_repr}) than this model ({cfg.input_norm}, {cfg.in_channels}, {cfg.input_repr})")
        teacher = NarrowConformer(tcfg)
        teacher.load_state_dict(tck["model"])
        teacher.to(device).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        if args.teacher_compile and device == "cuda":
            teacher = torch.compile(teacher)
        print(f"distillation from {args.teacher} (d_model {tcfg.d_model}), weight {args.kd_weight}, T {args.kd_temp}")
    kwriter = kreader = None
    if args.kd_cache_write or args.kd_cache:
        if args.sim != "cpp" or step != 0:
            sys.exit("--kd-cache(-write): the C++ simulator from step 0 only")
        from subnoise.kd_cache import CacheReader, CacheWriter, row_sums
        if args.kd_cache_write:
            if teacher is None:
                sys.exit("--kd-cache-write needs --teacher")
            kwriter = CacheWriter(args.kd_cache_write, args, args.teacher)
        else:
            if teacher is not None:
                sys.exit("--kd-cache replaces --teacher (pass one of them)")
            kreader = CacheReader(args.kd_cache, args)
            print(f"distillation from the cache {args.kd_cache} (teacher {kreader.meta['teacher']}), "
                  f"weight {args.kd_weight}, T {args.kd_temp}")
    elem_ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True) if args.aux_elem > 0 else None
    ctc = torch.nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    scaler = torch.amp.GradScaler(enabled=args.amp == "fp16")

    model.train()
    t0, seen, loss_ema, aux_ema = time.time(), 0, None, None
    pseudo_kept = pseudo_seen = 0
    best = float("inf")
    for batch in loader:
        if step >= args.steps:
            break
        key_mask, kinds = None, None
        if pool is not None:
            *batch, key_mask, kinds = mix_batch(batch, pool, n_real, args.real_key)
        if cpool is not None:      # the rows before the real ones
            *batch, key_mask, kinds = mix_batch(batch, cpool, n_call, False, key_mask=key_mask, kinds=kinds,
                                                end=batch[0].shape[0] - n_real)
        if upool is not None:      # the rows before the call and real ones
            *batch, key_mask, kinds = mix_batch(batch, upool, n_unl, False, key_mask=key_mask, kinds=kinds,
                                                end=batch[0].shape[0] - n_real - n_call)
        post = None
        if upool is not None and upool.post_idx is not None:
            from subnoise.real_data import sampled_posteriors
            u1 = batch[0].shape[0] - n_real - n_call
            p_idx, p_lp = sampled_posteriors(upool)
            if args.kd_mode == "pseudo":       # the rows become full-transcription rows with the teacher's text
                from subnoise.kd import pseudo_targets
                seqs, keep = pseudo_targets(p_idx[..., 0], p_lp[..., 0], BLANK_INDEX, CHARS.index(" "),
                                            args.pseudo_min_conf)
                u0 = u1 - n_unl
                parts = list(torch.split(batch[1], batch[2].tolist()))
                for j, (sq, k) in enumerate(zip(seqs, keep.tolist())):
                    if k:
                        parts[u0 + j] = torch.tensor(sq, dtype=batch[1].dtype)
                        kinds[u0 + j] = 0
                batch[1] = torch.cat(parts)
                batch[2] = torch.tensor([len(p_) for p_ in parts], dtype=torch.long)
                pseudo_kept += int(keep.sum())
                pseudo_seen += len(keep)
            else:
                post = (u1 - n_unl, u1) + (p_idx.to(device, non_blocking=True), p_lp.to(device, non_blocking=True))
        feats, targets, tlen, snr = batch[:4]
        ds.difficulty = min(1.0, 0.2 + 0.8 * step / max(args.curriculum_steps, 1))
        cached = None
        if kwriter is not None or kreader is not None:
            sums = row_sums(feats)
            if kreader is not None:
                cached = kreader.get(step)
                if not np.allclose(sums, cached[3], rtol=1e-9, atol=1e-6):
                    sys.exit(f"--kd-cache: step {step}'s batch differs from the cached one (max |diff| "
                             f"{np.abs(sums - cached[3]).max():.3g}): not the writer's data")
        feats = feats.to(device, non_blocking=True)
        if kwriter is not None:     # teacher only
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype,
                                                 enabled=amp_dtype is not None and device == "cuda"), \
                    sdpa_kernel(attn_backends):
                if getattr(teacher, "aux_key", None) is not None or getattr(getattr(teacher, "_orig_mod", None),
                                                                            "aux_key", None) is not None:
                    w_lp, w_key, _ = teacher(feats, return_aux=True)
                else:
                    w_lp, w_key = teacher(feats), None
            kwriter.add(step, w_lp, w_key, sums)
            step += 1
            seen += feats.shape[0]
            if step % 100 == 0:
                print(f"step {step} cached {seen / (time.time() - t0):.0f} samples/s", flush=True)
            continue
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        model.use_flex = args.flex and device == "cuda"       # off again below: evaluation runs SDPA
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None and device == "cuda"), \
                sdpa_kernel(attn_backends):
            if args.aux_elem > 0 or args.aux_trunc > 0 or args.aux_join > 0:
                outs = train_fwd(feats, return_aux=True, return_elem=args.aux_elem > 0,
                                 return_trunc=args.aux_trunc > 0, return_join=args.aux_join > 0)
                lp, key_logit, snr_pred = outs[:3]
                rest = list(outs[3:])
                elem_lp = rest.pop(0) if args.aux_elem > 0 else None
                trunc_logit = rest.pop(0) if args.aux_trunc > 0 else None
                join_logit = rest.pop(0) if args.aux_join > 0 else None
            elif use_aux:
                lp, key_logit, snr_pred = train_fwd(feats, return_aux=True)
            else:
                lp = train_fwd(feats)
            t_key = None
            if cached is not None:
                t_key = cached[2].to(device, non_blocking=True) if (args.kd_key > 0 and cached[2] is not None) else None
            if teacher is not None:
                with torch.no_grad():
                    if args.kd_key > 0:
                        t_lp, t_key, _ = teacher(feats, return_aux=True)
                    else:
                        t_lp = teacher(feats)
        model.use_flex = False
        lp = lp.float().transpose(0, 1)  # [T, B, C]
        in_len = torch.full((lp.shape[1],), lp.shape[0], dtype=torch.long)
        # full transcriptions: CTC; call-only rows: partial CTC (subnoise.partial_ctc.routed_ctc_loss)
        loss, loss_full, loss_call = routed_ctc_loss(lp, targets, tlen, kinds, ctc, args.call_weight, args.wild_penalty,
                                                     args.pctc_edge_blanks, args.call_loss)
        loss_ctc = (loss_full if loss_full is not None else loss).detach()   # logged 'ctc': full rows only
        if teacher is not None or post is not None or cached is not None:
            # rows with a teacher target: all (online teacher), the unlabeled rows' precomputed posteriors replace
            # the online teacher there (or are the only target)
            tau = args.kd_temp
            kd_rows = torch.zeros(lp.shape[1], device=lp.device)
            kd_on = torch.zeros(lp.shape[1], dtype=torch.bool, device=lp.device)
            if teacher is not None:
                kd_rows = dense_kd_rows(lp, t_lp.transpose(0, 1), tau)
                kd_on[:] = True
                if args.kd_skip_special:   # rows whose labels the teacher never learned (NaN = no target there)
                    sp = torch.zeros_like(kd_on)
                    for j in ((6, 7) if args.aux_trunc > 0 else ()) + ((8,) if args.aux_join > 0 else ()):
                        sp |= (torch.nan_to_num(batch[j].to(device, non_blocking=True), nan=0.0) > 0.5).any(1)
                    kd_on &= ~sp
                    if step < 3:
                        print(f"kd-skip-special: step {step}: {int(sp.sum())} of {len(sp)} rows without distillation",
                              flush=True)
            if cached is not None:      # the cached teacher: sparse top-k KL on every row
                kd_rows = sparse_kd_rows(lp, cached[0].to(device, non_blocking=True),
                                         cached[1].to(device, non_blocking=True), tau)
                kd_on[:] = True
            if post is not None:
                a_, b_, p_idx, p_lp = post
                kd_rows = kd_rows.clone()
                kd_rows[a_:b_] = sparse_kd_rows(lp[:, a_:b_], p_idx, p_lp, tau)
                kd_on[a_:b_] = True
            loss_kd = (kd_rows[kd_on].sum() / kd_on.sum().clamp(min=1) if args.kd_skip_special
                       else kd_rows[kd_on].mean()) * tau * tau
            loss = loss + args.kd_weight * loss_kd
        if elem_ctc is not None:
            from subnoise.model import element_targets
            parts = torch.split(targets, tlen.tolist())
            et = [element_targets(p_.tolist()) for p_ in parts]
            elp = elem_lp.float().transpose(0, 1)                          # [T, B, 5]
            T_ = elp.shape[0]
            ok = [i for i, y in enumerate(et) if y and len(y) + sum(a == b for a, b in zip(y, y[1:])) <= T_
                  and (kinds is None or int(kinds[i]) == 0)]     # not on call-only rows (their text is partial)
            if ok:
                flat = torch.tensor([c for i in ok for c in et[i]], dtype=torch.long)
                loss_elem = elem_ctc(elp[:, ok], flat, torch.full((len(ok),), T_, dtype=torch.long),
                                     torch.tensor([len(et[i]) for i in ok], dtype=torch.long))
                loss = loss + args.aux_elem * loss_elem
        if use_aux:
            key_t = batch[4].to(device, non_blocking=True)
            snr_t = batch[5].to(device, non_blocking=True)
            has = torch.isfinite(snr_t)
            if args.aux_weighting == "snr":
                w = torch.where(has, ((snr_t - args.aux_snr_lo) / (args.aux_snr_hi - args.aux_snr_lo)).clamp(0, 1),
                                torch.ones_like(snr_t))
            else:
                w = torch.ones_like(key_t)
            if key_mask is not None:
                w = w * key_mask.to(device, non_blocking=True)
            if args.aux_key > 0:
                bce = F.binary_cross_entropy_with_logits(key_logit.float(), key_t, reduction="none")
                loss_key = (bce * w).sum() / w.sum().clamp(min=1.0)
                loss = loss + args.aux_key * loss_key
            loss_kdkey = None
            if t_key is not None and key_mask is not None:
                wk = 1.0 - key_mask.to(device, non_blocking=True)            # rows / frames without key truth
                if wk.sum() > 0:
                    bce = F.binary_cross_entropy_with_logits(key_logit.float(), torch.sigmoid(t_key.float()),
                                                             reduction="none")
                    loss_kdkey = (bce * wk).sum() / wk.sum()
                    loss = loss + args.kd_key * loss_kdkey
            if args.aux_snr > 0 and has.any():
                tgt = (snr_t.clamp(-30, 50) / 10.0)[has]
                loss_snr = F.smooth_l1_loss(snr_pred.float()[has], tgt)
                loss = loss + args.aux_snr * loss_snr
            loss_trunc = None
            if args.aux_trunc > 0:       # word completeness: frames of the first / last word, NaN elsewhere
                tt = torch.stack([batch[6], batch[7]], -1).to(device, non_blocking=True)
                on = torch.isfinite(tt)
                loss_trunc = F.binary_cross_entropy_with_logits(
                    trunc_logit.float(), torch.nan_to_num(tt), reduction="none")
                loss_trunc = (loss_trunc * on).sum() / on.sum().clamp(min=1)
                loss = loss + args.aux_trunc * loss_trunc
            loss_join = None
            if args.aux_join > 0:        # run-together: letter junctions' frames, NaN elsewhere (and on real rows)
                jt = batch[8].to(device, non_blocking=True)
                on = torch.isfinite(jt)
                loss_join = F.binary_cross_entropy_with_logits(join_logit.float(), torch.nan_to_num(jt), reduction="none")
                loss_join = (loss_join * on).sum() / on.sum().clamp(min=1)
                loss = loss + args.aux_join * loss_join
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if ema is not None:     # decay warmed up (1 + s) / (10 + s): the average does not start pinned to the init
            with torch.no_grad():
                d = min(args.ema, (1 + step) / (10 + step))
                torch._foreach_lerp_(ema, [v.float() if v.dtype != torch.float32 else v for v in ema_src], 1 - d)
        seen += feats.shape[0]
        # Running means of the logged losses stay on the device (no .item() per step: a host sync each step left
        # the GPU idle while the next batch was prepared, ~18 % at d64); read only when printed.
        ld = loss.detach().float()
        loss_ema = ld if loss_ema is None else 0.98 * loss_ema + 0.02 * ld
        if use_aux:
            parts = {"ctc": loss_ctc}
            if teacher is not None or post is not None or cached is not None:
                parts["kd"] = loss_kd
            if elem_ctc is not None and ok:
                parts["elem"] = loss_elem
            if args.aux_key > 0:
                parts["key"] = loss_key
            if loss_kdkey is not None:
                parts["kdkey"] = loss_kdkey
            if args.aux_trunc > 0 and loss_trunc is not None:
                parts["trunc"] = loss_trunc
            if args.aux_join > 0 and loss_join is not None:
                parts["join"] = loss_join
            if args.aux_snr > 0 and has.any():
                parts["snr"] = loss_snr
            parts = {k: v.detach().float() for k, v in parts.items()}
            aux_ema = {k: v if aux_ema is None or k not in aux_ema else 0.98 * aux_ema[k] + 0.02 * v
                       for k, v in parts.items()}
        if step % 100 == 0:
            dt = time.time() - t0
            loss_ema = float(loss_ema)
            if use_aux and aux_ema:
                aux_ema = {k: float(v) for k, v in aux_ema.items()}
            aux_s = ("  " + " ".join(f"{k} {v:.3f}" for k, v in aux_ema.items())) if use_aux and aux_ema else ""
            print(f"step {step} loss {loss_ema:.3f}{aux_s} diff {ds.difficulty:.2f} lr {lr_at(step):.2e} "
                  f"{seen / dt:.0f} samples/s" + (f" pseudo kept {pseudo_kept / pseudo_seen:.0%}" if pseudo_seen else ""),
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            c, by = evaluate(model, val, device)
            print(f"[eval] step {step} train-dist CER {c * 100:.2f}%  by SNR500 (10 dB bins): " +
                  " ".join(f"{k}:{v * 100:.1f}" for k, v in by.items()), flush=True)
            q = quick(model, device, stream=args.quick_decode != "windowed")
            if args.quick_decode == "both":
                qw = quick(model, device)
                print(f"[quickw] step {step} mean CER {qw['mean'] * 100:.2f}%  " +
                      "  ".join(f"{k}:{v * 100:.1f}" for k, v in qw.items() if k != "mean"), flush=True)
            model.train()
            print(f"[quick] step {step} mean CER {q['mean'] * 100:.2f}%  " +
                  "  ".join(f"{k}:{v * 100:.1f}" for k, v in q.items() if k != "mean"), flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": vars(cfg),
                  "quick": q}
            torch.save(ck, out / "last.pt")
            if ema is not None:
                esd = model.state_dict()
                for k, v in zip(ema_keys, ema):
                    esd[k] = v.to(esd[k].dtype).clone()
                torch.save({**ck, "model": esd, "opt": None, "ema_decay": args.ema}, out / "ema.pt")
            if q["mean"] < best:
                best = q["mean"]
                torch.save(ck, out / "best.pt")
    if kwriter is not None:
        kwriter.flush()
        print(f"teacher outputs cached for {step} steps in {args.kd_cache_write}", flush=True)


if __name__ == "__main__":
    main()
