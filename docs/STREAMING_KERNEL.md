# Streaming kernel for M1 (design, 2026-12-25)

Agreed to write once streaming was confirmed: run13_s4 (all streaming pieces) beat run5a by 0.25 dB stitched and
0.32 dB decoded as one stream. This note specifies the C kernel that runs a stream-ready model in IonoSpotter,
computing every output frame once, for the M1 candidates (d64, d96; d128 as the teacher) within e04's budget.

## Why

e04's windowed decode (left 1 s, guard 2 s, step 3 s over 12 s windows) computes every output frame about twice:
~18 M multiply-adds per keyed channel-second at d64 (IonoSpotter measures ~0.6 ms on AVX2). A stream-ready model's
output frame depends only on a bounded receptive field, so a decoder can compute it once: d64 ~8 M, **d96 ~16.5 M
(within e04's budget)**, d128 ~28 M per keyed channel-second (docs: project-kernel-export memory, measured with
torch's FlopCounter plus attention by formula).

## The model contract (what the exporter must check)

A blob is accepted only for exactly this graph (the CODEX review found the current exporter writes unsupported
options silently; the whitelist is part of this work):

- input: 3 STFT bins around the line, **running normalisation** (`features.running_normalize`: log1p(mag / level)
  with the q90 level of the trailing 3 s, recomputed every `running_update` frames, plus the gain channel
  log(level / q20 floor)) → 2 input channels;
- front end: Conv2d 3×3 stride (2, 2) → **BatchNorm** (folded into the convolution at export) → ReLU → Conv2d 3×3
  stride (1, 2) → BatchNorm (folded) → ReLU → flatten → Linear → LayerNorm (as today, minus GroupNorm);
- no absolute position encoding; **relative position bias** per head, `rel_bias[h, clip(s − t, ±rel_max)]`;
- **banded attention**: a frame sees `attn_left` output frames back and `attn_right` ahead (run13_s4: 3 s / 0.5 s =
  100 / 17 frames at 30 ms);
- conformer blocks as today (macaron FFN, MHSA, depthwise conv kernel 15, LayerNorms), `n_layers` 3, 4 heads;
- width **templated**: d ∈ {64, 96, 128}, FFN 2d, head dim d/4 (16, 24, 32): the attention scale becomes 1/√(d/4)
  (today's hard-coded 0.25 is d64's);
- outputs: 42 CTC classes + the key-down logit (column 42, free in the 48-wide GEMM, as today); SNR head dropped;
  training-only heads (element CTC) dropped.
- exporter: refuses anything else (window-normalised input, GroupNorm, absolute positions, no band, other kernel
  sizes), and writes a blob version 2 with the shape fields; e04's v1 blobs keep loading through the old path.

## State per channel

| state | size (d96) | update |
|---|---|---|
| running-normalisation window (3 s of 3-bin magnitudes) + current level / gain | 100 × 3 floats + 2 | every input frame; quantiles every `running_update` frames |
| front-end conv history (2 input frames for conv1, 1 for conv2) | small | every input frame pair |
| per layer: K and V of the last `attn_left` frames, 4 heads | 3 × 2 × 100 × 96 floats ≈ 230 kB | ring buffer |
| per layer: the layer's input frames not yet complete (right context `attn_right` + conv k/2) | 3 × 24 × 96 floats | ring buffer |
| per layer: depthwise-conv history (14 frames) | 3 × 14 × 96 floats | ring buffer |

Measured (first cut, doubled K/V rings): 0.96 MB per channel at d96, 0.64 MB at d64: 2,000 channels ≈ 2 GB;
halving it is on the list.

## Processing

- **Blocks:** a call pushes B new output frames' worth of input (B = 16 output frames = 480 ms) for each of many
  channels. Each layer can finalise the frames whose right context (`attn_right` + conv k/2 = 24 frames at the
  layer's input) has arrived, so layer l lags its input by 24 frames; three layers + the front end's 2 frames give
  **~74 output frames ≈ 2.2 s** of algorithmic latency (as stream_forward's lookahead). A skimmer tolerates it
  (e04's windowed path waits ~3-5 s); M2's low-latency model would train a smaller right band (e.g. 0.25 s, 0 for
  the conv: causal) instead.
- **Batching across channels:** a block of one channel is only 16 rows, too few for the 6×16 GEMM tiles. The kernel
  stacks the blocks of up to 32 channels into one row matrix for every position-independent step (projections,
  FFNs, LayerNorm, the conv module's pointwise parts); attention and the depthwise convolution run per channel over
  their own caches. That keeps the GEMM efficiency of today's window kernel.
- **Attention:** scores against `attn_left + attn_right + 1` = 118 keys per frame and head, relative bias added from
  a precomputed per-head vector of 118 values, softmax, values; the same SIMD row code as today's `attn_rows`, with
  a key range instead of the whole window.
- **Line bin and re-tuning:** the channelizer gives the line; `stream_features`' re-pick of the 3-bin slice every 3 s
  stays outside the kernel (IonoSpotter's channel tracking); a re-pick resets nothing (the running level adapts).
- **Output and decoding:** per output frame 42 log-probs + key-down probability, handed to IonoSpotter's call reader
  as today and to a streaming greedy CTC with the silence rule and the word gate (0.5 with 3 s context: a word is
  committed when a confident character lies within 3 s, else after 3 s of no confident neighbour, so the gate adds at
  most 3 s of commit delay for isolated words only).

## Numerical reference and tests

- `subnoise/streaming.py stream_forward` equals one forward pass over the whole stream (tests/test_streaming.py);
  the kernel must match it: log-probs within 1e-3, key-down within 1e-3, identical greedy text on the bench's
  stream group, for every ISA (generic, SSE2, AVX2+FMA, NEON) and width.
- Block-size invariance: pushing 1, 7, 16 or 64 frames at a time gives identical output.
- Parity of the exporter's BatchNorm folding (per channel, eps) and of the running normalisation (C vs
  `running_normalize`, bit-for-bit on the quantile indices).

## Interface (C, used by IonoSpotter and the Python ctypes binding)

```c
dcws_model *dcws_load(const char *blob);                  // v2 blob: shape, weights, version
dcws_chan  *dcws_open(const dcws_model *m);              // zeroed state
int  dcws_push(dcws_chan **ch, int n_ch, const float *mag3 /* [n_ch][frames][3] */, int frames,
               float *logp /* [n_ch][out_frames][42] */, float *key /* [n_ch][out_frames] */);
int  dcws_flush(dcws_chan *ch, float *logp, float *key);  // end of a transmission: the remaining frames
void dcws_close(dcws_chan *ch);
```

## Status (2026-12-25)

Steps 1-3 done (first cut):
- `subnoise/export_stream.py`: blob v2 (BatchNorm folded, relative bias, band, contract check).
- `engine/kernel/stream/dcws_ref.c` → `libdcws_ref.so`: scalar reference, one channel, features input.
- `engine/kernel/stream/dcws.c` → `libdcws.so` (AVX2+FMA on x86-64-v3, NEON on ARM) and `libdcws_generic.so`
  (portable C): many channels per call (`dcws_push_multi` / `dcws_flush_multi`), GEMMs 6x16 over the ready frames
  of all channels, attention over contiguous transposed keys (doubled rings: no modulo in the inner loops),
  values accumulated in registers, depthwise conv vectorised over channels, **running normalisation in C**
  (q90 / q20 by selection every 8 frames, warm-up as `running_normalize`), at most 16 frames per stage per pass so
  rings stay fixed.
- `subnoise/kernel_stream.py` (ctypes: `run`, `run(mag=True)`, `run_multi`), `tests/test_kernel_stream.py`
  (8 tests): all three libraries equal one PyTorch pass at d64 / d96, block sizes 1-64, streams of 1-51 frames,
  run13_s4; magnitude input equal to `running_normalize` + PyTorch (warm-up, short streams, a keyed stretch);
  7 channels of different lengths batched = each alone (1e-5).

Speed, ms per keyed channel-second, one i5-13400 core while the machine ran training and evaluations (load ~22;
e04's own window kernel measured 1.54 here vs ~0.6 quiet, so divide by ~2.5 for a quiet machine):

| model | scalar ref | portable | AVX2 1 ch | AVX2 32 ch | state / ch |
|---|---|---|---|---|---|
| e04 window kernel (d64, 6 s windows every 3 s) | | | 1.54 | | |
| d64 streaming (run13_s4) | 7.2 | 2.4-2.7 | **0.89** | 0.93 | 0.64 MB |
| d96 streaming (M1 candidate) | 19.3 | 4.2 | **1.10** | 1.30 | 0.96 MB |
| d128 streaming | 42.0 | 5.8-6.9 | 2.81 | 1.82 | 1.28 MB |

So M1's d96 streaming model fits e04's budget with ~15-30 % to spare; d64 costs ~60 % of e04. Batching channels
does not help yet at d64/d96 (16 frames per channel already fill the GEMM tiles; 32 channels' state exceeds L2).
Next: quiet-machine numbers; halve the state (values need no doubled ring; float16 K/V); NEON test on ARM;
runtime ISA dispatch; per-ISA parity in CI; IonoSpotter integration (step 5).

## Work plan (about 2-3 days)

1. Exporter whitelist + blob v2 (shape fields, folded BatchNorm, relative-bias vectors, band) with round-trip tests.
2. Generic C streaming reference (scalar), parity with `stream_forward` at d64/d96.
3. SIMD paths from today's kernel (GEMM rows, attention rows over a key range, depthwise conv), cross-channel
   batching; parity per ISA.
4. ctypes binding (`subnoise/kernel.py`), the bench's `--stream` through the kernel, speed per keyed
   channel-second at 1 / 32 / 2,000 channels on one i5-13400 core vs e04's windowed kernel.
5. IonoSpotter integration (with the user / IonoSpotter's maintainers): channel open on detection, push per block,
   flush at the end of a transmission, posteriors to the call reader.

Risks: the 2.2 s lookahead (a smaller right band costs accuracy: measure before choosing); quantile recomputation
cost in the running normalisation (sort of 300 values every few frames: use a running selection); cache memory at
d128 for many channels; keeping the window kernel for e04's v1 blobs side by side.
