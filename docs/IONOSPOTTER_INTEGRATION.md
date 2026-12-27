# Integrating the streaming decoder into IonoSpotter (notes, 2026-12-26)

A plan for running an M1 model (q7_m1b: d96 streaming conformer; or a d64 variant) inside IonoSpotter as a CW
backend next to CW v4 (e04's DeepCW v2 narrow). Written from IonoSpotter 02a84f8 read only (docs/DEEPCW-V4.md,
src/engine/decode_cw_v4.{h,c}, dcw4_stitch.h); nothing there was built or run. For the user's decision on Monday
and for the IonoSpotter maintainers; nothing here changes IonoSpotter.

## What exists on our side

| piece | file | state |
|---|---|---|
| streaming network, many channels per call | engine/kernel/stream/dcws.c (`libdcws`, AVX2+FMA / NEON / generic) | equal to one PyTorch pass (tests/test_kernel_stream.py), multirate layers too |
| text decoding of the stream | engine/kernel/stream/dcwt.c (`libdcwt`) | greedy CTC, word gap rule (blank or silence), word gate; same text as the evaluation's decoding (tests/test_stream_text.py, real-clip parity) |
| running input normalisation | inside dcws (`dcws_open(m, mag_input=1)`: 3-bin magnitudes in) | bit-equal to features.running_normalize |
| exporter with a whitelist | subnoise/export_stream.py (blob v2) | refuses graphs the kernel does not run |
| reference decoder in Python | subnoise/stream_text.py, KernelDecoder(onepass=True) | the off-air and replay numbers below come from it |

Measured: d96 2.3 M cycles per keyed channel-second (e04's window kernel 2.2-2.5 M), d64 1.4 M (docs/KERNEL_PROFILE.md).
State 0.96 MB per open channel at d96 (0.64 MB at d64) before the planned halving.

## How CW v4 runs today (the slot we would fill)

- Per channel (250 Hz complex from the CW bank): a 20-point Hann DFT every 16 ms, 11 bins of 12.5 Hz, kept in a
  ring of max_segment + 2 s (14 s) for every channel, keyed or not; a keyed-line gate.
- Every 3 s on a keyed line: one window (6 s at L1 + G2 + S3) of the line bin and its two neighbours,
  noise_q90_log1p, through the network on a process-wide worker pool, one window in flight per channel.
- dcw4_stitch averages the windows; committed characters gather into words; a word goes out whole ("WORD ") with
  confidence = mean posterior of its characters, offset and SNR of the window that committed it; `· ` after 3 s of
  blank ends the over; the call reader (dcw4_callread) rescoring a closed word against MASTER.SCP needs the
  committed frames' log-probs for 12 s (`skim_dcw4_stitch_row`).
- Compute check (windows/s), load guard (late ticks pause the quietest band), SYNC mode for replays and the
  golden gate (generic ISA).

## The streaming backend ("v5"), step by step

1. **Channel lifecycle.** On gate open: `dcws_open`, then push a pre-roll from the existing 14 s frame ring (3 s:
   the running normalisation's window; the bench and the replay use 1 s of pre-roll and the level warm-up of
   `running_normalize`). Every tick: push the frames since the last push (any block size gives the same output; for
   GEMM efficiency batch the due channels of a band into one `dcws_push_multi`, up to 32 channels). On gate close
   after the hangover: `dcws_flush`, `dcwt_flush`, `dcws_close`. Idle channels hold no state (as v4).
2. **Input.** The three bins around the line, as magnitudes (the kernel normalises). The line re-pick every 3 s
   stays in IonoSpotter (v4 already measures the offset per keyed window); a re-pick resets nothing.
3. **Output per frame:** 42 log-probs + a key-down logit → `dcwt_push` for text; the same rows into a 12 s ring per
   open channel (67 KB) for the call reader (the role of `skim_dcw4_stitch_row`).
4. **Words to decode.h events.** dcwt gives text only today. Needed (our side, small): an event API, one record per
   closed word with its first / last output frame, mean and min character posterior, and whether an over break
   followed (blank ≥ break_s), so `decode_cw_v4.c`'s word path (confidence, FIX tokens, over break, frequency / SNR
   per word, pane-only words) can be reused unchanged.
5. **Threads.** dcws keeps a thread-local workspace (`dcws_release_workspace`); the v4 worker pool can run
   `dcws_push_multi` jobs instead of windows. One job per band and tick keeps channels' frames in order.
6. **Compute check and load guard.** Capacity becomes keyed channel-seconds per second (a push of N channels × 3 s
   timed), the same verdict thresholds. Late = a band's tick job not finished by the next tick.
7. **Golden gate.** `libdcws_generic` in SYNC mode (encoders round differently, as v4's).

## Open points (decisions or measurements before shipping)

- **Front end.** Our models train on e04's input: 3200 Hz audio, 256-point STFT (12.5 Hz bins, 80 ms window),
  15 ms hop (docs: decision-training-input). IonoSpotter's channel frames have the same bin spacing and window
  length but a **16 ms hop** and the channelizer's prototype response; v4 already feeds e04's model this way. For
  our model the 16/15 hop reads every speed 6.7 % faster. **Measured (27 Dec)** on the cw-morse1 test split, padded,
  front end on the labelled station, audio time-compressed by 15/16 (`eval_offair --time-scale 1.0667`): e04
  7.02 -> 7.10 % (+0.08, within noise), q7_m1b 2.96 -> 3.01 % (+0.04, within noise), q7_m1b_kd256 2.80 -> 2.93 %
  (+0.13 [+0.01, +0.25]); calls copied 96-97 % either way. At most ~0.1 point: the 16 ms frames can feed our models
  as they are; a 15 ms path or a fine-tune on channelizer frames only if the replay shows more. The channelizer's
  prototype response (window shape) is not part of this test.
- **Edge rule (agreed 27 Dec):** pre-roll >= 1 s (2-3 s preferred) from a look-ahead buffer ahead of the signal
  detector, flush only after the hangover's trailing noise; a character with less than a character space of noise
  to the stream edge is not decoded (decoder guard) and its word is flagged incomplete, so no shortened or
  remainder call is spotted.
- **Pre-roll matters** (lifecycle step 1): our models are clearly worse on audio that starts or stops at the signal
  (cw-morse1 cut vs padded clips: 8.6 vs 3.0 % CER for q7_m1b, label-tuned; first / last characters and the running
  normalisation's warm-up), so the 3 s pre-roll and the flush after the trailing silence are not optional.
- **Lookahead.** ~2.2 s algorithmic (attention band 0.5 s right + conv, per layer) plus the word gate's up to 3 s
  for isolated words: text 2-5 s behind the air, as v4's.
- **ISAs.** dcws: AVX2+FMA and SSE2 on x86-64 in one library, picked at load (27 Dec); NEON on AArch64 and on
  AArch32 (32-bit Raspberry Pi OS, `-mfpu=neon-vfpv4`), every hot loop vectorised; portable C elsewhere. ARM
  parity checked under qemu (docs/KERNEL_PROFILE.md); speed on devices: the benchmark pack
  (scripts/make_benchpack.py, `sh run.sh` on the target).
- **Memory.** 0.82 MB per open channel at d96 (values in a single ring since 27 Dec; float16 K/V would halve it again, needs a CER check); at
  300 keyed channels ≈ 250 MB.
- **Licences (user's decision).** IonoSpotter is GPL-3.0-or-later. dcws.c's SIMD structure follows SDRIAK's kernel
  (GPL-3.0-or-later): compatible. Weights: q7_m1b was trained on our simulator plus cw-morse1 clips (owner-
  authorised "for training and evaluating CW receivers", CC0 / CC BY 4.0 parts; the data itself is not
  redistributed). Models trained on OK1HRA's recordings (the call-label jobs) need OK1HRA's consent before their
  weights ship, even though the data stays local.
- **What it buys (evidence so far).** cw-morse1 real-air test: CER padded 4.7 % vs e04 8.9 %, call copies 94.9 vs
  92.8 %, no false text with the 0.5 + 3 s word gate (as e04). Blind contest replay (20 m CQ WW, one 5-min slice):
  level with e04 (113 / 102 / 70 calls raw / twice / policy vs 117 / 104 / 71); more slices running
  (runs/skimmer/s2_*). A live A/B against CW Skimmer Server (tap-score) decides, as for v4.

## Test plan

1. Our side: dcwt event API + tests; ARM NEON parity; SSE path or runtime dispatch; state halving.
2. Front-end check (above); fine-tune only if needed.
3. Offline in IonoSpotter: `ionospotter-replay` of the golden slices in SYNC with the new backend; compare feed
   lines and calls with v4 (as DEEPCW-V4.md's first replays).
4. Live A/B on hra2 against CW Skimmer Server and v4 (tap-score), one band first; the compute check and load guard
   under contest load.
