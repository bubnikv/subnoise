# Profiling the C kernels on real air (2026-12-25)

All four CPU kernels on the same real-air input, timed by hardware counters, then the streaming kernel optimised
until its instruction count per multiply-add matched e04's kernel.

## Method

- **Input** (`scripts/kernel_bench_data.py`): 120 of OK1HRA's CQ WW 2026 contest snippets (48 min of one-station
  channels, real IQ rendered to 8 kHz). For e04: the exact tiles e04's stitcher feeds the window kernel, recorded
  while e04's reference model decodes (1,080 tiles, mostly 400 frames = 6 s; **1.96 tile frames per audio frame**).
  For the streaming kernels: the 3-bin magnitude stream at the station's line (they normalise it themselves).
- **Harness** (`engine/kernel/bench/kbench.c`): loads a kernel library by path, runs the whole set, counts user-space
  cycles and instructions with `perf_event_open` plus thread CPU time; best of N. `engine/kernel/bench/ab.sh`
  interleaves two builds and checks their outputs against each other.
- **Pin to the P-cores** (`taskset -c 0-11` on the i5-13400). The CPU is hybrid: generic hardware counters count on
  the P-core PMU only, so a thread that migrates to an E-core (CPUs 12-15) is partly not counted. Unpinned runs
  undercounted by a random fraction (same build: 2.82 vs 3.43 M instructions); pinned, instruction counts are
  exact and repeatable.
- **The machine was fully loaded** (training + evaluations, load ~20 on 16 threads). Instructions are exact and
  load-independent; cycles vary ±10-15 % between runs of the same build and carry cache effects of the load; CPU
  milliseconds below are at that load. Re-run `ab.sh` on a quiet machine before relying on cycle differences
  under ~15 %.
- **Weights:** e04's own blob (written by `engine/tools/deepcw_narrow_extract.py`, sha256 pin `253ffb73…` matches);
  d64 streaming = run13_s4 (trained); d96 / d128 = random weights in the M1 shapes (the cost does not depend on the
  values; no trained d96 / d128 streaming model exists yet).

## Result (per second of audio on one channel, P-core, loaded machine)

| kernel | multiply-adds | instructions | cycles | instructions per MAC | CPU ms (loaded) |
|---|---|---|---|---|---|
| **e04 window kernel** (SDRIAK, unchanged) | 17.6 M | **6.20 M** | **2.20-2.46 M** | 0.35 | 0.57-0.69 |
| d64 streaming, before | 8.0 M | 5.85 M | 2.49-2.67 M | 0.73 | 0.68-0.82 |
| **d64 streaming, now** | 8.0 M | **3.31 M** | **1.36-1.45 M** | 0.41 | 0.38-0.41 |
| d96 streaming, before | 16.2 M | 8.77 M | 4.22-4.35 M | 0.54 | 1.07-1.20 |
| **d96 streaming, now** | 16.2 M | **5.73 M** | **2.30-2.34 M** | 0.35 | 0.62-0.82 |
| d128 streaming, before | 27.8 M | 12.59 M | 7.22-7.95 M | 0.45 | 1.95-2.22 |
| **d128 streaming, now** | 27.8 M | **8.94 M** | **4.08-4.11 M** | 0.32 | 1.04-1.32 |

Relative to e04 (cycles): **d64 ≈ 0.6x, d96 ≈ 1.0x, d128 ≈ 1.8x**. e04's ~0.6 ms per channel-second (IonoSpotter's
own figure) is reproduced pinned. Outputs of the optimised kernel vs the previous build on all 96,120 real
frames: top class identical everywhere; log-probs within 2.4e-4 (d64, trained weights) and 1.4e-6 (d96 / d128);
the 8 parity tests against PyTorch pass for the optimised, portable and scalar builds.

So: d96 streaming now costs about what e04 costs (within the noise), not less; d64 costs ~60 %. An earlier note
that d96 was 15-30 % under e04 came from wall-clock timing on the loaded machine and is withdrawn.

## What was slow, and what changed (streaming kernel, `engine/kernel/stream/dcws.c`)

Profiles with `perf record` / `perf annotate` on debug-info builds of the same flags:

| finding | share before | change |
|---|---|---|
| a pass's last GEMM rows (16 = 6 + 6 + 4) fell to a single-row loop with 2 FMA chains (~4 cycles per row and k vs ~1.25) | about half of GEMM time | micro-kernels for every row count 1-6, each with 8-12 FMA chains |
| front-end convolutions: scalar per-tap loops with a 64-bit division per ring access | ~11 % (d64) | two im2col products with expanded weights (one GEMM each) |
| ring index `t % cap` (integer division) everywhere | ~5 % | Lemire's fastmod |
| attention: bias filled by a clipped scalar loop; 8-key tail with one FMA chain; every query reloading its keys | ~15 % | blocks of 3-6 queries of one head over their common key window, bias read in place, padded keys masked, values in registers |
| running normalisation: two quickselects over 600 values every 8 frames (unpredictable branches) | 5-8 % | a sorted sliding window (exact: the same multiset), branchless binary search |
| libmvec `expf` calls in SiLU / GLU / softmax | ~5 % | inline Cephes polynomial (as SDRIAK's kernel), rcp + Newton for the sigmoid |
| keys written transposed with a stride of 2 K floats per frame | ~2 % | per dimension a run of the pass's frames |
| GEMM k loop | — | unrolled 4x (fewer loop instructions) |

Tried, no gain measurable on the loaded machine (kept off): weight panels outer in the GEMM (in, harmless), larger
passes (MAXP 32, block 64: −1 % instructions), several channels per call (4 / 8: −2 % instructions, cycles within
noise; channel state then exceeds L2). To re-check on a quiet machine: the d96 / d128 weights (1.9 / 3.3 MB) do not
fit a P-core's 1.25 MB L2, so batching rows across channels may pay off there.

## e04's window kernel (SDRIAK `deepcw_narrow_kernel.inc`)

Already efficient: IPC 2.8, 0.35 instructions per MAC; 35 % attention (full over each 6 s window), 49 % GEMM in
6x16 tiles with templated tails, 1.5 % front end. Its large cost is structural: the stitcher computes every frame
1.96 times, and with full attention and window normalisation nothing can be reused between windows. Loop unrolling
(`-funroll-loops`) cut its instructions 5 % with bit-identical output but no cycle gain (FMA-bound): not worth a
change to SDRIAK. Its numerics are pinned (front end bit-exact to ONNX Runtime, encoder to rounding), so no
reordering was attempted.

## Reproduce

```sh
python -I scripts/kernel_bench_data.py --n 120 --out /mnt/data/subnoise/derived/kbench   # inputs (local data)
python -I engine/tools/deepcw_narrow_extract.py ref/deepcw-engine/model_narrow.onnx /mnt/data/subnoise/derived/kbench/e04.fused
engine/kernel/build.sh && engine/kernel/stream/build.sh
cc -O2 -o engine/kernel/build/kbench engine/kernel/bench/kbench.c -ldl
taskset -c 0-11 engine/kernel/build/kbench e04 engine/kernel/build/libdcwn.so <e04.fused> <tiles.bin> --reps 5
taskset -c 0-11 engine/kernel/build/kbench stream engine/kernel/build/libdcws.so <d96.dcws> <mags.bin> --reps 5
engine/kernel/bench/ab.sh stream <libA.so> <libB.so> <blob.dcws>      # A/B with output parity
```

## Portable benchmark pack (27 Dec)

`python scripts/make_benchpack.py --out DIR` writes DIR and DIR.tar.gz (12 MB): dcws.c, a standalone driver
(engine/kernel/benchpack/dcwsbench.c: no dlopen, POSIX clocks, perf counters only where allowed), run.sh, 8 minutes
of simulator magnitude streams, random-weight blobs in the M1 shapes (d64 / d96 / d128) and this machine's AVX2
outputs as the reference. On a target (skimmer PC, Raspberry Pi, Android under Termux) `sh run.sh` needs only a C
compiler; it builds the SIMD and the portable variants, checks parity (log-probabilities within 0.02, top class
differing in at most 0.1 % of frames), reports CPU ms per channel-second (minimum, median, last/first for
throttling), state per channel, CPU frequencies and temperatures before and after, and one copy per CPU at once
(all cores busy). Here (i5-13400 P-core, loaded machine): d64 0.26, d96 0.46, d128 0.74 ms per channel-second with
AVX2; portable C 1.27 / 2.40 / 3.68 (an SSE build gains nothing by auto-vectorisation: 2.3 ms at d96).
NEON (27 Dec): micro-kernels for every row count (the remainder rows were scalar C), a 6 x 8 tile on AArch32
(16 vector registers) and an FMA fallback (vfmaq_n_f32 is AArch64-only); fastmod without __uint128_t on 32-bit.

## Every ISA vectorised, x86 runtime dispatch (27 Dec)

- One vector layer for all SIMD ISAs: 8-float vectors (AVX2 natively; SSE2 and NEON as two 128-bit registers) for
  attention, exponentials, SiLU / GLU and softmax sums, which ran as scalar C on ARM; 4-float micro-kernels for the
  GEMM on NEON and SSE2. The AVX2 macros are the previous intrinsics in the same order: AVX2 outputs are
  byte-identical to the previous build.
- x86-64: libdcws.so holds an AVX2+FMA and an SSE2 variant and picks one at load (dcws_dispatch.c,
  `__builtin_cpu_supports`; `DCWS_ISA=sse` forces SSE2; `dcws_isa()` names the choice). Pre-2013 PCs get SSE2
  instead of portable C. `DCWS_NO_SIMD` builds portable C (libdcws_generic.so, the parity reference).
- Speed here (d96, P-core, loaded machine): AVX2 0.44, SSE2 1.05, portable C 1.65 ms per channel-second.
- Parity: tests/test_kernel_stream.py (31 tests, SSE2 included); cross builds (gcc-aarch64-linux-gnu,
  gcc-arm-linux-gnueabihf) run under qemu-user against the AVX2 reference outputs of the benchmark pack:
  AArch64 NEON, AArch32 NEON with VFPv4 FMA and without, all within 2e-6 (top class identical in all 16,010
  frames). qemu gives correctness only; ARM speed needs the benchmark pack on a device.

## int8 matrix layers (28-29 Dec)

`dcws_set_int8(model, 1)` quantises the matrix layers at run time (no blob change): feed-forward, attention QKV and
output projections, pointwise convolutions, input projection, classifier; weights symmetric per output channel,
each input row (one frame's vector) quantised when used, integer dot products, y = acc s_x s_w + b. Attention
products, depthwise convolution, front end and norms stay float. The PyTorch reference is `subnoise/quant.py`
(`scripts/quant_ckpt.py` writes an emulating checkpoint for every evaluation script); kernel vs emulation agree to
rounding ties (tests/test_kernel_stream.py::test_int8_matches_emulation).

- **Fast only with an integer dot product** (picked at load; `dcws_int8_fast()` says which):
  - x86 AVX-VNNI (`vpdpbusd`, VEX): Intel 12th gen and later (also Alder Lake-N: N100 / N300), AMD Zen 5;
  - x86 AVX-512 VNNI + VL (the same instruction, EVEX at 256 bits; variant added 30 Dec, not yet run on such a CPU):
    AMD Zen 4, Intel Ice Lake / Tiger Lake / Rocket Lake (10th-11th gen), Cascade Lake and later Xeons;
  - ARMv8.2 dotprod (`sdot`): Cortex-A55 / A75 / A76 and later (Pi 5, most phones since ~2018, e.g. Exynos 1280 in
    the Galaxy A25), chosen at load on AArch64 (`getauxval` HWCAP_ASIMDDP).
  Elsewhere (Haswell-Comet Lake and Zen 1-3 PCs, Cortex-A53 / A72 / A73: Pi 3 / 4, older phones such as the Exynos 8895
  Note 8, AArch32, Red Pitaya) int8 runs in portable C, exact but ~2x slower than float: use float there. An AVX2
  int8 path without VNNI was considered and skipped: exact `vpmaddwd` needs as many instructions as float FMA.
- **Where int8 stops (30 Dec, perf on an E-core, d96, random weights, loaded machine):** the int8 matrix multiply is
  ~1.9x faster than float (hot loop all `vpdpbusd`, no spills), but it is only ~half of a float frame at 16 channels
  (float: GEMM 48 %, attention 22 %, pass / SiLU / exp / norms ~19 %, copies 4 %), so the frame gains ~1.3x (Amdahl).
  From 1 to 16 channels per call the GEMM samples do not grow, attention +57 %, `pass` +62 %, copies +44 %: each
  channel's keys / values and histories (0.82 MB / channel) leave the cache between a stacked layer's GEMM and its
  per-channel attention (16 channels = 13 MB vs the E-core cluster's 2 MB L2). Under load (3 other processes on the
  same 4-core E cluster) more channels per call never paid off: float 1 / 4 / 16 channels 1.23-1.44 / 1.41-1.59 /
  1.40-1.47, int8 0.88-0.91 / 1.03-1.07 / 1.11-1.14 ms per channel-second. So with int8, push few channels per
  call; further gains need the float parts (int8 attention products: a model-side change needing an accuracy check).
- **Exactness:** the integer cores agree exactly with each other (VNNI = portable C on the same floats); across
  ISAs the ~1e-6 float differences elsewhere occasionally move an activation across a rounding boundary (random d96
  weights: max |Δ log-prob| 0.016, top class 0.5-0.7 % of frames; `cross_check.sh` uses 0.05 / 1 % for int8).
- **Speed** (i5-13400, ms per channel-second, loaded machine, interleaved runs; random weights):

  | model | channels per call | core | float | int8 (VNNI) | speed-up |
  |---|---|---|---|---|---|
  | d96 | 1 | E-core | 2.10 | 1.14 | 1.8x |
  | d96 | 16 | E-core | 1.70 | 1.37 | 1.25x |
  | d128 | 1 | E-core | 4.2 | 2.1 | 2.0x |
  | d128 | 16 | E-core | 2.65 | 1.95 | 1.35x |
  | d96 / d128 | 1 | P-core | 1.36 / 2.58 | 0.65 / 1.09 | 2.1x / 2.4x (one run each) |

  With 16 channels per call the float GEMM already amortises well and attention (25 %) becomes the largest part;
  the int8 micro-kernel still spills registers (`vmovdqa` copies; E-cores run 256-bit VNNI at half rate): room
  left. Accuracy: synthetic quick bench (16 overs a point) float 6.54 % vs W8A8 6.56 % (q7_m1b_trunc_join, with
  QKV quantised); **real air (q7_m1b_trunc_join, label-tuned, prosigns): test padded 3.05 -> 3.09 % (+0.04
  [+0.01, +0.07], 7 clips better / 22 worse), independent validation 4.44 -> 4.47 % (+0.03, n.s.), letters +0.03 /
  +0.02: ~1 % relative.**
- **Tuning (29 Dec):** named accumulators for every row count 1-6 (GCC kept the accumulator array partly on the
  stack: ~2 moves per vpdpbusd), bit-identical output. E-core, interleaved: one channel d96 1.13 -> 0.94 ms
  (float ~2.2: **~2.3x**), d128 2.6 -> 1.74 ms (float ~5.2: **~3x**); 16 channels d96 1.46 -> 1.39 (float 1.83:
  1.3x), d128 ~1.9 (float ~2.6: 1.35x). With 16 channels the int8 products are 28 % of the time and attention
  (25 %) plus element-wise work (silu, exp, norms, copies: ~20 %) the rest: further int8 tuning cannot give much
  there. The AArch64 sdot kernel keeps its accumulators in registers (checked in the object code).

- **Element-wise clean-ups (29 Dec):** the per-frame input copy and the front end's im2col runs (2-3 floats each)
  no longer go through library memcpy / memmove calls (GCC's loop-idiom recognition, switched off for
  `front_step`); bit-identical. No measurable speed change on the loaded machine: most of the memmove time in the
  profile was the bench driver's own data loading. Fusing SiLU / GLU into the int8 epilogue and the norms would
  save at most ~3-5 % (within this machine's timing noise): not pursued. The remaining 16-channel levers were the
  attention band and int8 attention products. The band pilot q7_m1b_tj_nb (1 s / 0.25 s instead of 3 s / 0.5 s)
  cut kernel time only 10-12 % (float) / 14-17 % (int8) at 1 and 16 channels, and cost +0.5 CER points on real air:
  rejected. Attention is therefore not the bulk of the cost at d96, and int8 attention products (at most ~10 %)
  are not worth their accuracy risk either.

## int8 attention (30 Dec)

`dcws_set_attn8(m, 1)` (Python `StreamKernel.set_attn8`, eval option `@kernel,int8,attn8`): subnoise/quant.attn_int8 in
C, independent of `dcws_set_int8`, for channels opened afterwards (head widths 16 / 24 / 32).
- Keys and values are quantised once when written: int8 per head vector with one scale. The rings become int8
  (keys [dh/4][slots][4], values in groups of 4 frames), so channel state drops from 0.86 to 0.52 MB at d96.
- Scores are q8 · k8 integer dot products (vpdpbusd, u8 query + 128 with the key-sum correction; ARM sdot), scaled
  in shared float code, softmax in float.
- Output: probabilities × value scales per query row to u8 (row max → 255), then an integer dot product with the
  int8 values (vpdpbusd u8 × s8; ARM sdot with p − 128 plus 128 × the window's value sums).
- Accuracy: on validation (W8A8 + int8 attention emulation, trunc_join) +0.03 [−0.04, +0.09] windowed and +0.03
  [−0.01, +0.08] one-pass against float, both n.s. The kernel equals the emulation to ~1e-5 (tests/test_kernel_stream.py
  test_attn8_matches_emulation). ARM: dotprod equals ARM portable C exactly, and is within tolerance of x86 VNNI
  (1.1 % top flips on the random-weight pack; x86 portable C vs VNNI already shows 1.0 % with int8 matrices alone).
- Speed (i5-13400 E-core, real trunc_join, loaded machine, paired medians of 9): int8 attention on top of int8
  matrices −7 % at 1 channel per call, −20 % at 4, −21 % at 16; int8 + int8 attention vs float −45 / −44 / −39 %.
  It removes most of int8's 16-channel penalty (cache: the smaller state).
- Found by AddressSanitizer on the way: the int8 matrix layers' row-scale buffer grew only with rows × width. More
  rows of a narrower layer than any earlier call then wrote past it (several channels per call in one thread). Fixed
  (q8_rows tracks both capacities); regression test test_int8_many_channels_then_more_rows.
