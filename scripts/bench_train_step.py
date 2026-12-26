"""GPU throughput of the training step alone (no simulator): train.py's step on a fixed batch kept on the GPU.

    python -I scripts/bench_train_step.py --preset m1b --variants sdpa flex flex+graphs --steps 60

Each variant: NarrowConformer of the preset (train.py's options), bf16 autocast + bf16 LayerNorm, torch.compile,
CTC + key loss, fused AdamW, gradient clipping, exactly as train.py; the batch is random features and random
targets (the arithmetic does not depend on the values). Reports samples/s (after warm-up), peak memory, and an
estimate of the model FLOPs per sample (torch's FlopCounter on one forward; training ~3x) and the achieved TFLOPS.
Variants: sdpa (today's path), flex (NarrowConformer.use_flex), +graphs (compile mode reduce-overhead),
+b128 (batch 128), +tf32.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRESETS = {   # train.py options of the queue's models (and teacher candidates)
    "m1a": dict(d_model=64, ff_dim=128),
    "m1b": dict(d_model=96, ff_dim=192, input_norm="running", frontend_norm="batch", pos_enc="rel", attn_left=100,
                attn_right=17, in_channels=2),
    "t256s": dict(d_model=256, ff_dim=512, n_heads=8, input_norm="running", frontend_norm="batch", pos_enc="rel",
                  attn_left=100, attn_right=34, in_channels=2),
    # full-context teacher candidates (no band: every frame sees the whole window)
    "t256f": dict(d_model=256, ff_dim=1024, n_heads=4, n_layers=6, input_norm="running", frontend_norm="batch",
                  pos_enc="rel", in_channels=2),
    "t256fa": dict(d_model=256, ff_dim=1024, n_heads=4, n_layers=6, input_norm="running", frontend_norm="batch",
                   pos_enc="abs", in_channels=2),                  # absolute positions: no bias, flash attention
    "t384fa": dict(d_model=384, ff_dim=1536, n_heads=6, n_layers=8, input_norm="running", frontend_norm="batch",
                   pos_enc="abs", in_channels=2),
    "t384f": dict(d_model=384, ff_dim=1536, n_heads=6, n_layers=8, input_norm="running", frontend_norm="batch",
                  pos_enc="rel", in_channels=2),
}


def run(preset: str, variant: str, steps: int, warm: int):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from subnoise.config import BLANK_INDEX, ModelConfig
    from subnoise.model import NarrowConformer, use_bf16_layernorm
    parts = set(variant.split("+"))
    batch = 128 if "b128" in parts else 32 if "b32" in parts else 64
    torch.backends.cuda.matmul.allow_tf32 = "tf32" in parts
    torch.backends.cudnn.allow_tf32 = "tf32" in parts
    cfg = ModelConfig(**{**PRESETS[preset], "dropout": 0.0, "aux_heads": True})
    dev = "cuda"
    model = NarrowConformer(cfg).to(dev)
    use_bf16_layernorm(model)
    model.use_flex = "flex" in parts
    mode = "reduce-overhead" if "graphs" in parts else None
    fwd = torch.compile(model, mode=mode)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    ctc = torch.nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(batch, cfg.in_channels, 801, 3, generator=g).to(dev)
    tlen = torch.randint(10, 60, (batch,), generator=g)
    targets = torch.randint(0, 40, (int(tlen.sum()),), generator=g)
    key_t = torch.rand(batch, 401, generator=g).round().to(dev)
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(backends):
            lp, key, _ = fwd(x, return_aux=True)
        lpt = lp.float().transpose(0, 1)
        loss = ctc(lpt, targets, torch.full((batch,), lpt.shape[0], dtype=torch.long), tlen)
        loss = loss + 0.2 * F.binary_cross_entropy_with_logits(key.float(), key_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        return loss
    torch.cuda.reset_peak_memory_stats()
    t_c = time.time()
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    t_c = time.time() - t_c
    t0 = time.time()
    for _ in range(steps):
        loss = step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    from torch.utils.flop_counter import FlopCounterMode
    model.use_flex = False
    with FlopCounterMode(display=False) as fc, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()(x[:1], return_aux=True)
    fl = 3 * fc.get_total_flops()                  # forward + backward per sample
    sps = steps * batch / dt
    return dict(preset=preset, variant=variant, params=sum(p.numel() for p in model.parameters()),
                sps=sps, mem=torch.cuda.max_memory_allocated() / 2**30, tflops=sps * fl / 1e12, gflop=fl / 1e9,
                warm_s=t_c, loss=float(loss.detach()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", nargs="+", default=["m1b"], choices=sorted(PRESETS))
    ap.add_argument("--variants", nargs="+", default=["sdpa", "flex"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warm", type=int, default=15)
    ap.add_argument("--one", nargs=2, metavar=("PRESET", "VARIANT"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:                                  # a child: one measurement, a JSON line on stdout
        import json
        print("RESULT " + json.dumps(run(a.one[0], a.one[1], a.steps, a.warm)), flush=True)
        return
    print("| preset | variant | params | samples/s | peak GiB | GFLOP/sample (train) | TFLOPS | warm-up s |")
    print("|---|---|---|---|---|---|---|---|")
    import json
    import subprocess
    for p in a.preset:
        for v in a.variants:                   # each in its own process: no shared memory or compile caches
            r = subprocess.run([sys.executable, "-I", __file__, "--one", p, v, "--steps", str(a.steps), "--warm",
                                str(a.warm)], capture_output=True, text=True)
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")), None)
            if line is None:
                err = (r.stderr.strip().splitlines() or ["?"])[-1]
                print(f"| {p} | {v} | failed: {err[:110]} |||||||", flush=True)
                continue
            r = json.loads(line[7:])
            print(f"| {p} | {v} | {r['params'] / 1e6:.2f} M | {r['sps']:.0f} | {r['mem']:.2f} | {r['gflop']:.1f} | "
                  f"{r['tflops']:.2f} | {r['warm_s']:.0f} |", flush=True)


if __name__ == "__main__":
    main()
