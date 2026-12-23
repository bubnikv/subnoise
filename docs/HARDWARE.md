# Hardware choice

Analysis from 2026-12-23. Prices are Czech retail including 21 % VAT where given in CZK, US street prices
otherwise; they move fast, so check them before buying. Capacities other than the i5-13400's are
estimates, not measurements.

## Training

**What limits it now** (i5-13400 + RTX 3050 6 GB, measured):

| | Samples/s |
|---|---|
| Compiled GPU training step (12 s windows) | ~1,870 |
| C++ simulator stream, 12 threads | ~1,550 |
| Training, full difficulty (both near their limit) | ~1,300 |

The model (199 k parameters) is limited by GPU memory bandwidth and many small kernels, not arithmetic.
VRAM does not matter (under 4 GB even at batch 512), and host-to-GPU transfer is negligible (~12 MB/s).

**Recommendation, in order:**

1. **Free first:** the deferred C++ simulator micro-optimisations (estimated 2–3×) and a few PyTorch
   changes (direct SDPA, LayerNorm in bf16, CUDA graphs). Together about 1.7–2× training speed. Without the
   simulator speed-up, no new GPU helps: the simulator caps training at ~1,500 samples/s.
2. **Then an RTX 5070 Ti 16 GB** (~33,000 CZK, US ~$1,400) or a **used RTX 4080** (eBay ~$1,050–1,220,
   no warranty): about 3× training speed, 4–5× with a faster CPU for the simulator (Ryzen 9 9950X).
   A 16 GB card can also train 2–4 runs at once, which suits seed replicates.

**Not recommended for training:**
- RTX 5090: ~3.5× MSRP in 2026, needs a CPU and power-supply upgrade too.
- NVIDIA DGX Spark: only ~273 GB/s of memory bandwidth, close to the 3050 for this model.
- Used RTX 3090: you pay for 24 GB we don't need.
- Apple: PyTorch on Apple GPUs has no `torch.compile`; a hand-written Metal trainer would take months, and
  the same effort in CUDA runs faster on a cheaper card.
- CPU-only training: 3–10× slower than now.

Before buying, rent a cloud GPU with many CPU cores for an hour and run the actual pipeline.

## Skimming (inference)

**Measured cost** (SDRIAK `hints/sdriak/DeepCW.md`, i5-13400, fused AVX2 kernel, stitcher L/G/S 1/2/3):

| Item | Cost |
|---|---|
| Keyed channel (gate open) | 0.41 ms per second of audio |
| Idle channel | 0.02 ms/s |
| Channelizer | ~0.3 % of a core per 96 kHz band |
| Impulse repair (optional) | ~5–10 % of a core per band |
| Whole machine | ~12,900 keyed channels at 2/3 load |

**What a realistic skimmer needs** (estimated keyed shares, not measured on a band):

- 9 bands, CW segments, 96 kHz each: ~6,900 channels.
- Normal day: 150–350 keyed. Contest peak (CQWW): ~1,500–2,000 keyed, 4,000 with safety margin.
- CPU at a contest peak: **~1.5 cores** with an FPGA receiver (Red Pitaya, Hermes-Lite 2, ANAN), **~3–3.5
  cores** with a direct-sampling RX888, whose stream the CPU splits into bands.

So any machine below runs a full 9-band contest skimmer with large headroom. The receiver type matters more
than the computer. ionospotter's CQWW recordings could calibrate the keyed counts.

**Four-year cost of a 24/7 contest-capable skimmer** (electricity 6 CZK/kWh, so 1 W for 4 years ≈
210 CZK; average power estimated):

| Machine | Purchase (CZK) | Average power | 4-year energy (CZK) | **4-year total (CZK)** |
|---|---|---|---|---|
| **Existing PC** (i5-13400) | 0 | ~50–60 W | 10,500–12,600 | **~10,500–12,600** |
| **Mac mini M6** (16 GB) | 25,990 | ~10–15 W | 2,100–3,200 | **~28,000–29,000** |
| New PC, Core i5-14400 (16 GB DDR5) | ~19,500 | ~50–60 W | 10,500–12,600 | ~30,000–32,000 |
| Mac mini M5 Pro | 47,990 | | | not needed at this scale |
| Ryzen 9 9950X PC / Mac Studio M5 Max (69,990) | | | | for tens of thousands of decoders |

**Decision:**
- **Keep using the existing PC** for skimming. It's the cheapest by far and has ample headroom.
- **If a dedicated, quiet, always-on box is wanted: the Mac mini M6 base model** (25,990 CZK). Its CPU
  runs the existing NEON kernel. It's at an estimated 35–40 % load at a contest peak even with an RX888,
  and draws a quarter of a PC's power. Benchmark the NEON kernel on one before buying.
- Larger scale only: Ryzen 9 9950X in Eco mode for tens of thousands of decoders (~2.3 CZK per decoder over
  4 years at full load); a GPU from ~100,000 decoders (~1 CZK per decoder), once a batched GPU inference
  engine exists.

## Power scaling

The averages above model power as linear between idle and full load. Real machines scale clock and
voltage down at partial load, and a skimmer runs at 15–35 % load at a contest peak and under 10 % on a
normal day. So the averages are, if anything, a little high: perhaps 5–10 W lower for a PC.

The dominant term is the platform's idle floor: about 25–50 W for a PC (chipset, RAM, fans, power-supply
losses at low load; an idle RTX 3050 alone draws ~8–12 W), a few watts for a Mac mini. The ranking does
not change.

For a 24/7 PC skimmer:
- cap the CPU's package power (~35 W is plenty) or turn off turbo;
- remove or power down an unused discrete GPU;
- use the powersave governor and enable deep C-states.

To measure instead of estimate, read the wall power (or RAPL, which needs root) with the fused kernel at
0 / 300 / 2,000 / 4,000 keyed channels. That needs `engine/` built standalone first.

## Apple specifics

- **NEON is CPU SIMD.** The fused kernel's NEON build runs on the CPU cores; the Mac estimates assume it.
- **The Neural Engine (ANE)** is reachable only through Core ML: convert the PyTorch model (fp16, fixed
  window shapes, batched). Feasible in days, performance uncertain, and the per-op device placement must
  be checked.
- **The GPU (Metal)** needs the kernel restructured for batches. MLX takes 1–3 days, hand-written Metal
  1–3 weeks. Not needed at skimmer scale.
