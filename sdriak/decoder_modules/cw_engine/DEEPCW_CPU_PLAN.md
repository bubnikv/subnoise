# DeepCW narrow model on the CPU — plan

Goal: hundreds of keyed CW channels on the DeepCW v2 narrow model
(`model_narrow.onnx`, e04/deepcw-engine `c18fce5`, sha256 `fc80c4ba…46e5`,
MIT) on a CPU only.

- **Today:** about 4.2 cores for 300 keyed channels.
- **Target:** under 0.5 cores.

Background is in `DEEPCW_EXPLAINER.html` (structure, cost model) and
`DeepCW.md` (backends, measurements).

## Baseline, established

| | |
|---|---|
| Steady-state window | 7 s = 438 input frames at 62.5 fps (4 s left context + 2 s freeze guard + 1 s step), 219 encoder frames |
| Cost per window | 61 MMAC: linear 42 M, attention 18 M, front end 0.6 M |
| Measured rate | 4.3 GMAC/s per core: batch 1, one thread, cw_bench `dcw2n`. The wide models reach ~10 on the same core, so the narrow one is overhead-bound |
| One keyed channel | one window per second at 1 s ticks |

## Working rules

- Never run cmake, msbuild or any compiler. The user builds in Visual Studio
  and reports the result, so write code that compiles on the first try on
  MSVC, GCC and Clang.
- No `git commit` or push unless the user asks in that turn.
  - Commit messages: a lowercase area prefix (`cw_engine: …`), then a dense
    body with the cause and the measurements.
  - No Claude co-author trailer.
- Once the user reviews a change, show the diff and wait. Don't keep
  rewriting.
- Comments and docs describe the current code only. No "used to", "FIXED" or
  revision narration.
- C++ style:
  - members `m_name`, private, with const getters;
  - class constants `kName`;
  - one-line accessors in the class body;
  - C++17 and the standard library.
- Ported code keeps its origin and licence marks. The narrow model and
  e04's reference code are MIT, © 2026 e04: carry that notice wherever their
  weights or logic land.

## Step 0 — measure

`experiments/deepcw_throughput` (target `cw_engine_deepcw_throughput`,
committed `99b9d7c6`) has never been compiled. Fix what the first build
reports. Then have the user run:

```
cw_engine_deepcw_throughput --model narrow --path <model_narrow.onnx> --ort <onnxruntime.dll>
cw_engine_deepcw_throughput --model narrow --mode raw --threads 1 --workers 1,2,4,8,<cores> --batch 1,8,32,64,128,256 --ftz
```

Record these:

- `ch/core` at batch 1 against the best configuration;
- whether `cores` exceeds workers × threads (ONNX Runtime threads spinning);
- the batch-consistency Δ;
- raw against runtime mode at equal settings.

Every later step adds its own row to this table. Keep the numbers in this
file under "Results".

## Step 1 — runtime defaults

These are code changes. Choose the values from step 0's numbers.

1. `deepcw_runtime.cpp`: lift the `workers` clamp 1..8 to 1..64, in both the
   runtime constructor and `DeepcwV2Config::from_env`.
2. `DeepcwV2Config`, narrow model only:
   - `threads` 1;
   - `workers` = hardware threads − 2, at least 1;
   - `batch` 64 to 128, whatever step 0 shows.

   Keep the wide and v1 defaults unless step 0 shows otherwise for them.
3. `DeepcwRuntime::worker_main`: set FTZ/DAZ at thread start, under the same
   `__SSE__ || _M_X64` guard the benchmark uses. On ARM64, FPCR.FZ is the
   equivalent; leave it out unless it is measured.
4. `ort_shim.cpp`, when intra-op threads > 1: add the session config entry
   `session.intra_op.allow_spinning` = `"0"` (`AddSessionConfigEntry`), so
   idle pool threads don't burn a core beside the channelizer. Measure it
   with step 0's `cores` column.
5. Keep the staggered ticks (`m_tick_phase`). On a CPU they spread the load
   evenly, and the queue still collects windows of equal length.

**Acceptance:** `ch/core` in runtime mode within 10 % of the best raw
figure. `deepcw2_test` is unchanged.

## Step 2 — cheaper streaming, the same model

These are measurements on cw_bench (`experiments/cw_bench`, configuration
`dcw2n`, `--tail 4`). Use 10 overs per point; differences of a few points
of CER are noise.

| Experiment | How | Expected cost cut |
|---|---|---|
| 2 s step | `SKIM_DEEPCW2_STEP=2` (exists) | 2× |
| 2 s left context | new `SKIM_DEEPCW2_CONTEXT` → `DeepcwStitchConfig::left_context_s` | 1.4× |
| both | | 2.8× |

Run AWGN at −6, −3 and 0 dB, ITU poor at 0, +10 and +20 dB, flat 3 Hz at
+10 dB, and two-path beat at +10 dB. All at 24 WPM; then 12 and 35 WPM for
the winner.

**Acceptance:** CER no worse than the 1 s / 4 s defaults beyond the noise.
Latency grows by the step, so report it.

## Step 3 — the narrow model in C++ (the main work)

A fused forward pass that replaces ONNX Runtime for the narrow model.

- **Exact:** the same arithmetic as the graph, in fp32.
- **Fast:** windows of a batch become SIMD lanes, so every operation is a
  dense vector operation with no horizontal reductions.
- **Self-contained:** the backend then runs without ONNX Runtime at all,
  including on Android.

### 3.1 The graph, exactly

Read from the pinned file (287 nodes; opset 18; PyTorch 2.10 export). Input
`x[B, 1, T, 3]`, values ≥ 0 after `noise_q90_log1p`. Output
`log_probs[B, Te, 42]`, with `Te = (T − 1) / 2 + 1` (integer division).

Tensor layouts in the file differ by node type, so pin them down per
weight when the loader is written:

| Node | Weight stored as | Computes |
|---|---|---|
| `MatMul` | `W[in, out]` | `y = x · W + b` |
| `Gemm`, `transB=1` | `W[out, in]` | `y = x · Wᵀ + b` |
| `Conv` 1-D, kernel 1 | `W[out, in, 1]` | `y[o] = Σᵢ W[o, i] · x[i] + b[o]` |
| `Conv` 2-D | `W[Cout, Cin, kT, kF]` | on input `[B, C, T, F]`, zero padding |

**Front end**

1. **Input quantisation.** `q = saturate_u8(round_half_even(x / 0.013635747))`,
   then `x' = q · 0.013635747`. Zero point 0. `round_half_even` is
   `std::nearbyint` in the default rounding mode, not `std::round`.
2. **Conv A:** 1→12, kernel 3×3, stride (2, 2), pads 1, **no bias**.
   - Weights: int8 per output channel, `w = q · scale[o]`, zero point 0;
     dequantise once at load.
   - Output `[12, Te, 2]`: frequency (3 + 2 − 3) / 2 + 1 = 2.
3. **GroupNorm A**, 6 groups of 2 channels:
   - Statistics per group over its 2 × Te × 2 elements: mean, biased
     (population) variance, ε 1e-5, `(v − μ) / sqrt(σ² + ε)`.
   - The InstanceNorm scale and bias in the file are 1 and 0; then the
     per-channel affine `· γ[12] + β[12]`.
   - ReLU.
4. **Activation quantisation:** scale 0.040496472, uint8, zero point 0, as in
   step 1.
5. **Conv B:** 12→24, kernel 3×3, stride (1, 2), pads 1, no bias, int8
   weights per channel. Output `[24, Te, 1]`.
6. **GroupNorm B**, 8 groups of 3 channels, over 3 × Te × 1 elements, as
   above. ReLU.
7. **Flatten** `[24, Te, 1]` → `[Te, 24]`. The feature index is c · F + f
   with F = 1, so it is the channel.

**Encoder input**

8. Linear 24→64 (`MatMul` + bias), then **LayerNorm** (ε 1e-5, over the 64
   features, with affine).
9. **Add the position code after that LayerNorm, unscaled:**
   - `pe[t, 2i] = sin(t · div[i])`, `pe[t, 2i + 1] = cos(t · div[i])`;
   - t = 0..Te−1 counted from the window start, i = 0..31;
   - `div` is the 32-element initialiser of the `Mul` feeding `Sin`/`Cos`
     (the standard `exp(−ln 10000 · 2i / 64)`). Read it from the file; don't
     recompute it.

   Precompute the table per T.

**Three Conformer blocks**, each on residual stream `h[Te, 64]`:

10. **½FFN:** `h += 0.5 · W₂ · SiLU(W₁ · LN(h) + b₁) + b₂`, with 64→128→64
    and `SiLU(z) = z · σ(z)`.
11. **Multi-head self-attention** on `u = LN(h)`:
    - `[q | k | v] = u · W_in + b_in` with `W_in[64, 192]`: columns 0..63 are
      q, 64..127 k, 128..191 v.
    - 4 heads of 16: head j uses columns 16j..16j+15 of each.
    - Scale **q and k by 0.5 each** (= 1/√16 overall).
    - `A = softmax_s(q_t · k_s)` over all s, no mask; `o_t = Σ_s A_ts v_s`.
    - Concatenate the heads in order, then the output projection (`Gemm`,
      `W[64, 64]` as `[out, in]`): `h += o · W_outᵀ + b_out`.
12. **Conv module** on `u = LN(h)`:
    - pointwise 64→128 (+ bias);
    - GLU over the channels: `a · σ(b)`, with a = channels 0..63 and
      b = 64..127;
    - depthwise conv along time, kernel 15, zero pads 7, with bias (a
      BatchNorm is folded into it);
    - SiLU;
    - pointwise 64→64 (+ bias);
    - `h +=` the result.
13. **½FFN** again, as in step 10, with the block's second FFN weights.
14. **LayerNorm**, the block's final norm: `h = LN(h)`. The next block's
    FFN norm then follows it. That is two LayerNorms in a row between
    blocks, as the graph has them.

**Head**

15. After block 3's final LayerNorm, **one more LayerNorm** (the encoder
    norm), then Linear 64→42 (+ bias), then a log-softmax over the 42
    classes.

**Counts to check the reading against:**

| Op | Count |
|---|---|
| `LayerNormalization` | 17 (1 input + 3 × 5 + 1 encoder) |
| `Sigmoid` | 12 |
| `Softmax` | 3 |
| `Conv` | 11 |
| `InstanceNormalization` | 2 |
| Parameters | 199,331 |

To dump the graph in node order:

```python
# python -I dump.py model_narrow.onnx   (pip install onnx numpy, in a venv)
import sys, onnx
from onnx import numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
W = {i.name: numpy_helper.to_array(i) for i in g.initializer}
d = lambda x: (f"#{W[x].tolist()}" if W[x].size <= 4 else f"W{list(W[x].shape)}:{x}") if x in W else x
for n in g.node:
    at = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
    print(f"{n.op_type:22s} {','.join(d(i) for i in n.input)} -> {','.join(n.output)} {at}")
```

### 3.2 Loading the weights

Parse the pinned `.onnx` file directly in C++; don't ship a second
artefact. This keeps one sha256 pin (already checked by
`deepcw_model_mismatch`) and one file to install.

**The reader.** A minimal protobuf reader, a few hundred lines, written for
this layout only (no generated code):

- **Wire format:** varints, length-delimited fields and fixed32/64; skip
  every field it doesn't know.
- **Path:** `ModelProto.graph` (field 7) → `GraphProto.initializer`
  (field 5).
- **`TensorProto` fields:** `dims` (1, packed or not), `data_type` (2: 1 =
  float, 3 = int8, 2 = uint8, 7 = int64), `name` (8), `raw_data` (9,
  little-endian). Also accept `float_data` (4) and `int32_data` (5), in case
  a value is stored that way.

**Graph nodes.** The scalars and the GLU/attention structure are fixed for
this file. Don't interpret the graph at run time. But to bind initialisers
to roles robustly:

- walk `GraphProto.node` (field 1) as well: `op_type` (4), `input` (1),
  `output` (2);
- bind each weight by the node that consumes it;
- or bind by initialiser name, with every name and shape listed in one table
  and checked at load.

Either way, a file of the right hash and the wrong reading must fail loudly
at load, never at decode time.

**Load-time work:**

- dequantise the int8 conv weights;
- transpose every weight into the layout the kernels want;
- precompute nothing that depends on T.

### 3.3 Data layout and kernels

**Lanes.** A batch of L windows of equal T, with L = 8 (AVX2) or 16
(AVX-512); NEON uses 2 × 4. Every activation is `[time][feature][lane]`, so
each scalar operation of the graph becomes one vector operation across L
windows:

- linear layers: broadcast one weight, FMA it into L lanes;
- LayerNorm over features: a per-lane reduction, done with vertical adds;
- attention per (t, s) pair: vertical dot products over 16 features;
- the depthwise conv along time: vertical;
- GroupNorm: per lane over the group's elements.

No transposes, no horizontal reductions anywhere.

**Partial batches.** Pad the lane dimension with dummy windows (copies of a
real one) and drop their outputs. Padding the batch dimension is exact;
padding in time is not.

**Memory per batch of 8 lanes:**

| Buffer | Size |
|---|---|
| Residual stream | 219 × 64 × 8 × 4 B = 450 KB |
| FFN hidden | 900 KB |
| Weights | 800 KB, read-only, shared by every worker; fits L2 |

**Attention, streamed per query frame.** For each t:

1. scores over all s;
2. the per-lane max;
3. exp and sum;
4. the weighted sum of v.

This never materialises a [Te × Te] matrix; the working set is Te × L
floats per head.

**Blocking** for the linear layers: a register tile of a few outputs × 2–4
frames × L lanes, with the weights streamed from L1/L2. At K = 64/128 this
is compute-bound once blocked.

**SIMD.** A small wrapper type (`Vec` with add, mul, fma, max, a vector
exp and a vector sigmoid) with three back ends:

- AVX2+FMA intrinsics on x86-64;
- NEON on arm64;
- scalar elsewhere: the reference, and the 32-bit Android fallback.

Compile the AVX2 kernels in their own translation unit with `/arch:AVX2`
or `-mavx2 -mfma`, and dispatch on CPUID at load time, with an SSE or
scalar path for older CPUs. The repo has no SIMD helper for this, and VOLK
is the wrong shape for it.

**Transcendentals.**

- First version: `std::exp` per lane, exact against the reference.
- Then a vectorised `exp` with < 2 ulp error (Cephes-style polynomial,
  range-reduced), accepted only if the gates in 3.5 still pass.

`sin`/`cos` only appear in the position table (precomputed), and `log`
only in the final log-softmax: 42 values per frame, so per-lane `std::log`
is fine.

**Threads.** One batch runs on one thread. Parallelism comes from the
runtime's workers taking different batches; no intra-op threading.

### 3.4 Integration

- **New files:**
  - `src/engine/deepcw_native.{h,cpp}`: the loader and the scalar reference
    forward;
  - `src/engine/deepcw_native_avx2.cpp` and `deepcw_native_neon.cpp`: the
    kernels;
  - `src/engine/onnx_reader.{h,cpp}`: the protobuf subset.
- **Interface.** `DeepcwRuntime` today holds an ONNX Runtime session.
  Introduce a small interface:

  ```cpp
  class DeepcwEngine {
  public:
      virtual ~DeepcwEngine() = default;
      // tiles[n][T][bins] → logp[n][To][42]; false on failure
      virtual bool run(const float *tiles, size_t n, unsigned T,
                       std::vector<float> &logp, std::string *error) const = 0;
      virtual std::string info() const = 0;
  };
  ```

  - Implementations: the existing ONNX Runtime session, wrapped, and
    `DeepcwNarrowNative`.
  - `worker_batch` and `infer` call through it.
  - The output-shape check stays: native produces `ceil(T / 2)` frames by
    construction, and the check guards the ONNX path.
- **Selection.** `DeepcwRuntimeConfig::engine` = `"ort"` | `"native"`, set
  from `SKIM_DEEPCW2_ENGINE`.
  - `native` is valid only for `kDeepcwModelV2Narrow` at first.
  - It needs no ONNX Runtime library: `ensure_session` must not open
    `SkimOrt` for it.
  - Default `ort` until the gates pass and the user agrees to switch.
- **Batching.** The native engine's batch is a multiple of L. The worker's
  equal-length collection already provides batches of equal T; round each
  run up to whole lane groups, padding the batch dimension only.
- **Build.** The new sources go under `OPT_BUILD_CW_DEEPCW` in
  `decoder_modules/cw_engine/CMakeLists.txt`, with per-file SIMD flags:
  - MSVC: `set_source_files_properties(... COMPILE_OPTIONS /arch:AVX2)`;
  - GCC/Clang: `-mavx2 -mfma`;
  - x86 only; NEON is the arm64 baseline and needs no flag.
- **Licence.** The forward pass reimplements e04's network from the MIT
  model. Put e04's MIT notice in `deepcw_native.cpp`'s header, beside the
  GPL notice, in the style of `decode_deepcw2.cpp`.

### 3.5 Verification

A new gate, `src/deepcw_native_test.cpp`, registered like `deepcw2_test`
(exit 77 = skipped without `SKIM_DEEPCW2_NARROW_MODEL`; it also needs
`SKIM_ORT_LIB` for the comparisons):

- **(L) Loader.** Every tensor is present with its expected shape and
  dtype. The parameter count is 199,331. A truncated or altered file fails
  to load with a message.
- **(R) Reference against ONNX Runtime.**
  - Tiles: synthetic Rayleigh plus keyed line (as in `deepcw_throughput`),
    and noise-only, at T = 438, 437 (odd), 126 (2 s) and 750 (12 s).
  - Compare the scalar native forward against ONNX Runtime with graph
    optimisations **disabled**. With `ORT_ENABLE_ALL` the CPU provider may
    fuse the QDQ convs into integer kernels, so the reference must be the
    plain graph. Add an optimisation-level option to `SkimOrtSession::create`
    for this.
  - Pass: max |Δ log-prob| ≤ 1e-4.
  - Pass: the per-frame argmax is identical wherever the top-two margin
    exceeds 1e-3.
- **(V) SIMD against scalar.** Same tiles, L lanes of different tiles, and
  a partial batch. Pass: max |Δ| ≤ 1e-5, the argmax identical.
- **(D) Against the default ONNX Runtime** (`ORT_ENABLE_ALL`). Report the
  max |Δ|, informational only. Gate only on the greedy CTC text of each
  tile being identical.
- **(B) End to end.** cw_bench `dcw2n` with `SKIM_DEEPCW2_ENGINE=native`
  against `ort` on the step-2 conditions. The text should be identical or
  within the noise; investigate any systematic difference before going on.

**Debugging aid.** A Python script, `experiments/deepcw_native/intermediates.py`
(onnx + onnxruntime + numpy in a venv, run with `python -I`):

- adds every intermediate tensor to the graph outputs;
- runs a tile written by the C++ test;
- writes each tensor to a `.npy` file.

The C++ side can dump the same points (after each front-end stage, after
each block's sub-modules) for a layer-by-layer diff. Write this first: it
turns "logits differ" into "the GLU split is reversed".

### 3.6 Order of work

1. `onnx_reader` with the loader table and gate (L).
2. Scalar reference forward: plain loops, `[time][feature]` for one window.
   Gate (R) against ONNX Runtime with optimisations disabled.
3. Lane layout plus the AVX2 kernels; gate (V). Then NEON on the same gate.
4. Integrate behind `SKIM_DEEPCW2_ENGINE=native`. Add `--engine native` to
   `deepcw_throughput` and measure. Expected: 20–25 GMAC/s per core on AVX2,
   i.e. 300–400 keyed channels per core at 7 s / 1 s.
5. Gates (D) and (B). Then the vectorised exp/sigmoid, re-running
   (V)–(B).
6. Report to the user and propose making `native` the narrow model's
   default.

### 3.7 Later, for the same kernel

- **v2 wide** has the same block structure at d 192, 6 blocks, k 17, 6
  heads of 32. The front end is 3 convs (32/64/96 channels; the first has
  stride (2, 2); ReLU; QDQ), Linear 864→192, and an input LayerNorm.
  Generalise the kernel over d, the head count, k and the block count. Read
  the wide graph the same way (3.1) before assuming the norms sit in the
  same places.
- **The wide tile's zero bins.** 54 of its 65 bins are zero in this engine.
  Conv A has no bias, so its outputs whose receptive field is all-zero are
  exactly zero and need no computing. They still enter the GroupNorm
  statistics, as zeros, and must be counted there. This is exact and saves
  much of the wide model's front end (~15 % of its cost).

## Step 4 — WPM-adaptive time decimation (approximate)

The model was trained on 5–60 WPM, so a slow station read at a coarser hop
looks like a faster one.

- **Hop k × 16 ms**, with k = ⌊40 / WPM⌋ clamped to 1..3:
  - 12 WPM → k = 3, read as 36 WPM;
  - 20 WPM → k = 2;
  - 25 WPM and above → k = 1.
- **The front end.** `decode_deepcw2.cpp` takes the 20-point DFT every 4
  samples of the 250 Hz channel (`m_hop`). With k it takes it every 4k
  samples, keeping the 80 ms window.
- **The ring and stitcher** run at fps / k:
  - construct the stitcher with `frames_per_second / k`;
  - its seconds-based constants (context, guard, ramps, the 2.01 s word gap)
    stay in seconds and convert to frames by the new rate;
  - the ring holds frames at the new rate.
- **When k changes.** Decide it when the gate opens, from the WPM estimate
  the channel already keeps (`window_stats`), and hold it for the over.
  Changing it mid-stream means a stitcher `restart` and a ring flush, so
  only allow it at an over boundary.
- **Cost.** Linear work falls by k, attention by k².
- **Measure** in cw_bench at 10, 12, 15, 18 and 20 WPM (k = 1 against the
  adaptive k): AWGN at −6/−3/0 dB, then ITU poor and flat 3 Hz at +10 dB.
  Accept only if CER stays within the noise.
  - Watch dits shorter than two encoder frames: at k = 3 an encoder frame is
    96 ms.
  - Watch character merges at the word-gap boundary.

## Step 5 — int8 encoder (approximate, only if needed)

After step 3, int8 mostly buys compute. The weights already sit in L2, so
there is no memory-bandwidth gain. Only do this if steps 1–4 leave the
target unmet.

- **Weights:** int8, symmetric, one scale per output channel.
- **Activations:** int8 or uint8 with a per-tensor scale, calibrated on
  cw_bench tiles (99.99th percentile), for the linear layers' inputs.
- **Kept in fp32:** LayerNorm, softmax, GLU/SiLU, the residual stream.
- **Kernels:** `vpdpbusd` (VNNI) or `sdot`/`smmla` (ARM). These want 4 (or
  8) consecutive K values per lane, so the layout becomes
  `[time][K/4][lane][4]` for the quantised operands.
- **Gate:** CER on step 2's conditions within the noise against the fp32
  native engine. Logit tolerance is no gate here.

## Budget

| After | Cores for 300 keyed channels (estimates) |
|---|---|
| today (batch 1) | ≈ 4.2 |
| step 1 | ≈ 1.8 |
| step 3 | ≈ 0.7 → 0.4 when tuned |
| step 2 (2 s step) | ≈ 0.2–0.35 |
| step 4 (slow stations) | ≈ 0.15–0.25 |
| step 5 | ≈ 0.1 |

The gate, which skips idle channels, comes on top.

## Questions for the user

- Step 0's output.
- Lifting the worker clamp: change the defaults, or opt-in only?
- When the native engine passes its gates, should it become the narrow
  model's default, with ONNX Runtime kept for the wide models and CUDA?

## Results

(Fill in per step: machine, CPU, compiler, the `deepcw_throughput` best
row, `ch/core`, and the cw_bench CER table.)
