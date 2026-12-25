# The big evaluation session, and the roadmap to three models (plan, 2026-12-25)

## Goals (user, 2026-12-25)

- **M1 — IonoSpotter model.** Not more costly than DeepCW v2 narrow (e04) as IonoSpotter runs it today (a C forward
  pass on the host CPU, about 0.6 ms per keyed channel-second on AVX2, ~18 M multiply-adds with the stitcher), but
  better and more reliable. Its outputs should support a CTC beam search (and IonoSpotter's call reader, which
  re-reads against MASTER.SCP and could soft-combine repeats); possibly trained through the beam search
  (minimum-risk training).
- **M2 — DX and contest super model.** For real-world DXing: supporting a CW operator or automating exchanges with
  DX stations, and as an automated contest station, in both roles: the running station (CQ, many callers) and the
  calling station (search and pounce: one run station among other callers). No hard compute limit (desktop/GPU),
  but streaming with low latency.
- **M3 — annotation super model.** Labels received IQ for M1 and M2 to train on: self-supervised and/or from CW
  Skimmer spots of the world (RBN) and of the same receiver. Spots annotate only the callsign reliably, so those
  labels weigh more than self-supervised decodes.

## Where we stand

**Decoders in our harness (each with a gate against its upstream; docs/EXTERNAL_DECODERS.md):**

| decoder | kind, size | real air: cw-morse1 test CER as cut / padded / < 10 dB padded | false chars/h, real noise | notes |
|---|---|---|---|---|
| e04 DeepCW v2 narrow | conformer CTC, 0.2 M, windowed | 7.9 / 8.9 / 16.4 % | 6-18 | the M1 baseline |
| run5a (ours, d64) | same shape as e04, + key head | 12.7 / 8.4 / 16.0 % | 40-178 | bench −1.05 dB vs e04 |
| run8 (ours, d128) | 3.35× e04's arithmetic | 16.4 / 7.5 / 13.9 % | 37-90 (0-2 with word gate 0.7 + 3 s) | best of ours |
| run13_s4 (ours, d64 streaming) | all streaming pieces | (not yet off air) | | bench −0.25 dB stitched, **−0.32 dB as one stream** vs run5a |
| CWformer field v5 | causal conformer, ~20 M | **4.3** / 6.5 / 15.1 % | 0-23 | needs a CW filter; ~170× e04's CPU; behind e04 on simulated audio |
| CW-Former v1 | offline conformer, ~19.5 M | 40.4 / running | 32 | synthetic-only predecessor |
| DeepCW v2 standard / v1 / web app | 3.6 M / 3.6 M / narrow + app | 8.5 / 8.5 / 8.6 % as cut | 16-41 / 1 / 10 | none beats e04 narrow |
| DeepFist (live / offline) | CNN + TCN, 3.3 M | 33.1 / 14.4 % as cut | 19 | |
| morseformer | conformer + RNN-T, 4.1 M | 35.7 / 20.8 % | 206 | fails > 30 WPM |

**What steers the plan:**
- Our simulator is the right backbone for weak and fading signals: simulator-trained run8 beats real-trained
  CWformer on weak real signals and by 2.4-2.9 dB on simulated ones. The annotated real data is skewed toward
  readable signals (cw-morse1 median 9 dB in 250 Hz), while 20-23 % of the stations in CQ WW 2026 were never heard
  better than 10 dB by any skimmer. Real data is for realism (fists, receivers, interference, crops), a minority.
- CWformer's real-air lead is domain training (it trained on 34 of cw-morse1's 36 train recordings, none of the
  test ones), which Stage A now copies (queue 6: run16_real, run16_realkey).
- Measured gains so far (bench, vs run5a): width 128 −0.91 dB, relative position bias −0.52, streaming −0.25 to
  −0.32, dropout 0 −0.22. Coherent inputs lost (+1.05 / +3.67 dB). Tight-cut training (run15_edge) helped padded
  real air (7.4 vs 8.4 %) but hurt as-cut clips.
- False text is fixed at decode time (context-aware word gate: free on the bench, at or below e04's false text).
- Compute: d64 stitched = e04's cost; d64 streaming 8 M MAC per keyed channel-second, **d96 streaming 16.5 M:
  within e04's 18 M stitched budget**; d128 streaming 28 M (1.5×). The fused C kernel runs d64 windows (AVX2 5.9 ms
  per 12 s window); a streaming kernel and a templated width are not written yet.
- Data: cw-morse1 (135k reviewed clips, 1.8 M marks, 69 GB masters, 2 M candidate windows); OK1HRA CQ WW 2026 IQ
  (18 of 254 pieces, 35 GB so far; decoders' logs, CW Skimmer on the same receiver, RBN); RBN archive (6,388 days);
  CQ WW logs (~21k); ARRL practice. IonoSpotter (ref/ionospotter) already has a skimmer comparison against CW
  Skimmer (`skimmer-compare/`) and a call-constrained forced-alignment oracle (`kws-oracle.py`).

## Part A — the evaluation session

### A1. Decoders

- **Tier 1, integrated:** e04 narrow, DeepCW v2 standard, DeepCW v1, DeepCW web app (normal mode), CWformer v5
  (int8), CW-Former v1 (int8, fp32), DeepFist (live, offline), morseformer (live, contest), ours (run5a, run7,
  run8, run9b, run12, run13_s4 stitched and streaming, run15_edge, run16_*), each ours raw and with the word gate.
- **Tier 2, to integrate (in-process, weights public):** encse/morse-decoder (causal CNN + LSTM, element CTC, tone
  heads; ONNX), cho45/morse-decoder-2026 (streaming conformer with boundary/WPM heads; quantised ONNX), ELMR CWNet
  (CNN-TCN-BiGRU, 0.8 M; ONNX), bigsk05 gocw (95k, key state + duration rules), Takahashi cw-decoder, CWformer fp32
  (released export), DeepCW web app pile-up mode. About half a day each for the first three, an hour for the rest.
- **Tier 3, classical controls:** IonoSpotter's own decoders v3.1 / v4.1 (replayed IQ or its logs; it is the
  deployment target), SDRIAK's classical decoders (`engine/`), CW Skimmer (via its spots only).
- **Needs a decision:** AA6KJ cw-nn (native C wideband neural skimmer; running it means compiling third-party code:
  a container), morsedesk (proprietary; local only).

### A2. Conditions and metrics

One harness (`scripts/eval_suite.py`, to write) feeds every decoder the same audio through its own pipeline, at a
receiver-like level through a CW filter (CWformer needs it), with the clip's tone known or found (both reported).

**Synthetic (audio path, the bench's renderer and our simulator):**

| axis | settings |
|---|---|
| SNR | −12 … +20 dB in 500 Hz, 2 dB steps; thresholds at 10 % and 3 % CER |
| fading | static; ITU good / moderate / poor; low/high latitude; flat 0.1 / 1 / 3 / 10 Hz; flutter 10 Hz; auroral 30-50 Hz |
| QRM | co-channel 8-40 Hz at −20 … +6 dB; near 25-150 Hz; far 150-700 Hz; **pile-ups** of 2-5 callers; carriers |
| QRN | impulse rates 0.1-8/s at 5-35 dB; crackle; power line; radar (new bench groups) |
| keying | paddle / bug / straight / cootie; jitter 0-30 %; weight 2.4-4.5; dit ratio; speed drift; chirp, clicks, drift; **Farnsworth** whole and per word; 5-50 WPM |
| text | random letters, alphanumeric groups, ham exchanges, words and calls, prose; short messages; pauses; tight edges |
| receiver | AGC on/off, filter 250-2700 Hz, frequency offset, level |
| no signal | every noise kind alone (false text) |

**Real:**

| set | what it measures |
|---|---|
| cw-morse1 test (3 recordings), validation (15; 2 shared with train) | real air as cut and padded (padding **shaped like the clip's noise**, not white: fix eval_offair) |
| real clips under simulated channels (`eval_faded_real.py`) | real fists × controlled fading × SNR |
| ARRL W1AW practice (5-40 WPM; Farnsworth below 18) | clean speed range, Farnsworth |
| noise recordings, empty IQ slots | false text |
| cw-morse1 sessions with handoffs; CWformer's held-out "confirmation" set | station changes; a set CWformer did not train on |
| **OK1HRA CQ WW (IQ through IonoSpotter's channelizer) + CW Skimmer + RBN** | the real arbiter: callsign recall vs CW Skimmer and RBN, busts, false spots, by SNR |

**Metrics (each decoder, each condition):** CER (payload and strict, i.e. counting false text), SNR at 10 % / 3 % CER,
callsigns copied exactly and busted per 100, exchange tokens correct, first / last character, false call- and
report-shaped strings per hour, word-space accuracy, prosigns, **latency** (mark end → permanent character, p50 /
p95), and **calibration** of the character posteriors (expected calibration error; matters for beam search, gates and
IonoSpotter's call reader).

**Fairness rules:** recordings any decoder trained on are flagged per decoder (contamination table); verdicts only
on held-out data; same audio for all; each decoder in its own published pipeline; the tone known vs found reported
separately; seeds fixed.

### A3. Compute cost

Per decoder: parameters; multiply-adds per audio second (PyTorch FlopCounter, ONNX graph profiling, or by formula);
CPU real-time factor on one thread and on four (i5-13400; onnxruntime / PyTorch / the C kernel where one exists);
GPU throughput in batches (RTX 3050: our PyTorch models and the morseformer port; external ONNX needs
onnxruntime-gpu, not installed); memory; and the deployment number that matters: **CPU per keyed channel-second at a
contest peak of ~2,000 channels** (stitched vs streaming), next to IonoSpotter's 0.6 ms. ARM NEON only if hardware is
available.

### A4. Output heads: benefits and quirks

| head | who | benefit | quirk |
|---|---|---|---|
| character CTC (41-65 classes) | all CTC decoders | simple, no alignment | spikes are sparse; timing only near character ends |
| prosign tokens (`<AR> <BT> <KN> <SK>`…) | CWformer, CW-Former v1, DeepFist | procedure copied as sent | ambiguous with letter pairs (AR vs A R); scoring must map them |
| Morse-pattern CTC (`.-`, `-...`) | morsedesk | alphabet-independent (Cyrillic, Wabun) | needs an LM to become letters |
| RNN-T (prediction network) | morseformer | implicit language model | the implicit LM hallucinates: false text in 95 % of noise segments |
| key state per frame | ours, CWformer (training), gocw | timing, silence rule, gates; free on the kernel | shares the network's mistakes (key gate failed) |
| SNR per frame (training) | ours | privileged supervision | unused at decode so far |
| element CTC (dit, dah, gaps) | CWformer (training), encse | explicit Morse structure | another loss to weigh |
| pitch / carrier | CWformer (training), encse | tracking, station changes, target locking | needs a pitch reference in the labels |
| boundary / WPM | cho45 | segmentation, speed | |
| spelling head | CWformer (option) | rare characters share statistics with common ones | kernel work |
| confidence (posterior) | all | gates, beam search, call readers | must be calibrated |

### A5. Running it

Tier 1 overnight: all decoders on a compact grid (about 25 h of audio; the slow ones are DeepFist live, CWformer and
morseformer at 0.07-0.2 real-time factor, so four 2-thread processes in parallel, 12-20 h wall). Tier 2: the top five
on the full grid. Results go into one table (decoder × condition × metric, CSV), reports regenerated from it.

## Part B — roadmap per model

### M1: the IonoSpotter model (budget: e04's cost)

- **Architecture candidates:** (a) d64 windowed, exactly e04's shape (fused kernel today), improved by training only;
  (b) **d96 streaming**, within e04's stitched budget (16.5 vs 18 M MAC per keyed channel-second), with relative
  position bias, dropout 0 and the key head. Needs the streaming kernel (docs/STREAMING_KERNEL.md, agreed once
  run13_s4 confirmed streaming: it did) and a templated width.
- **Training:** simulator backbone (with Farnsworth, more noise-only windows weighted to SSB / power line, tight
  edges) + 25 % real cw-morse1 windows (Stage A) + real clips under simulated channels and noise (A3 augmentation) +
  distillation from our own wider model (run8 / a d256 teacher), sequence-level. Auxiliary training-only heads:
  element CTC, pitch residual, contrastive space supervision (CWformer's), one change per run.
- **Decoding:** context-aware word gate; calibrated posteriors (temperature fitted on held-out data) and the key
  state passed to IonoSpotter's call reader; a CTC prefix beam search with the structure grammar (calls, reports,
  procedure; even over all calls) and a weak, flagged MASTER.SCP prior; soft-combining of repeated calls (IonoSpotter's
  plan, step 6).
- **Training through the beam search:** minimum-risk (MBR/MWER) fine-tuning with a cost that charges invented call /
  report strings heavily and deletions normally, once the beam search exists.
- **Acceptance:** at or below e04 on every metric of A2 (bench, real as cut and padded, false call/report strings,
  callsign recall, latency) at ≤ 0.6 ms per keyed channel-second on AVX2, verified inside IonoSpotter's replay
  (`skimmer-compare/`).

### M2: the DX and contest super model

- **Needs:** weak and fading DX; pile-ups (several callers near zero beat); both roles (run station: separate callers,
  partial calls, decide "?" / AGN; calling station: lock on the run station among callers); station changes;
  latency below ~0.4 s after a letter ends (CWformer's p95 is 0.35 s); a calibrated confidence per character.
- **Model:** causal streaming conformer in CWformer's class (d256 × 12, ~20 M) on a wider input (a few hundred Hz of
  spectrum around the target, so neighbours are visible), conditioned on the **target pitch** (which station to copy);
  heads: CTC with prosign tokens, key state, pitch track, station change (docs/STATION_CHANGE.md), confidence;
  training as M1's recipe plus pile-up and exchange scenes, OK1HRA pseudo-labels (M3) and real-noise augmentation of
  real clips; MBR fine-tuning.
- **Above the acoustics, not inside it (docs/DECODING_POLICY.md):** exchange grammar per contest, a weak flagged call
  prior, a QSO state machine, and the automation policy.
- **Rules:** automated operation must respect the licence (a control operator) and contest rules (most categories
  require a human operator); design it as operator support first, automation only where permitted.
- **Evaluation:** pile-up and handoff scenes, OK1HRA run frequencies, latency, calls copied / busted, exchanges.

### M3: the annotation super model

- **Inputs:** OK1HRA wideband IQ (CQ WW 2026, other sessions incl. diversity pairs), cw-morse1 masters and 2 M
  windows; labels from RBN spots (time, frequency, call, SNR, WPM, number of skimmers), CW Skimmer on the same receiver,
  IonoSpotter's own taps, consensus call lists from the CQ WW logs.
- **Pipeline:**
  1. channelize and detect keyed lines (IonoSpotter's replay / SDRIAK's channelizer);
  2. align spots to (channel, time) by frequency and time;
  3. **call-constrained forced alignment** (IonoSpotter's `kws-oracle.py` method with our CTC posteriors): where in the
     window the spotted call is, at what confidence, against decoy calls (false-alarm rate);
  4. an **offline annotator**: a large bidirectional (non-causal) model with the whole QSO as context, beam search
     constrained by the aligned calls, an ensemble with CWformer (filtered), run8 and IonoSpotter v4, giving full text
     with per-character confidence;
  5. **label weights:** calls confirmed by ≥ 2 skimmers (or CW Skimmer on the same receiver) 1.0; text two decoders
     agree on 0.5; one confident teacher 0.2; the rest masked (**partial CTC with wildcards**, CWformer uses it);
  6. **self-supervised pre-training** (masked-frame prediction, wav2vec 2.0 / BEST-RQ style) of M2 / M3 encoders on
     thousands of hours of unlabelled channels; M1 benefits by distillation;
  7. **noisy-student iterations:** annotate → train → re-annotate, auditing coverage by SNR and fading at every round
     (no drift toward strong, easy signals);
  8. **validation:** a small human-checked set (a stratified hour or two), held-out hours, recall against RBN.

## Part C — next steps

**Now (running):** queue 6 (run16_sim control, run16_fw Farnsworth, then run16_real / run16_realkey once the real
windows are prepared) and the real clips under simulated channels (`runs/faded/v1`).

1. **Results of queue 6 and the faded clips** → choose the next base (real data yes/no, Farnsworth yes/no) and the word
   gate default.
2. **Commit and push** (nothing committed since 03c95eb).
3. **The harness** (`scripts/eval_suite.py`, ~1 day): shaped-noise padding in eval_offair; new synthetic groups (QRN,
   pile-ups, Farnsworth, keying quality) on the audio path; latency; calibration; the compute benchmark; one results
   table; the report.
4. **Tier 2 decoders** (~1 day): encse, cho45, ELMR CWNet, gocw, CWformer fp32, DeepCW pile-up mode.
5. **Tier 1 session overnight**, then tier 2.
6. **M1:** write docs/STREAMING_KERNEL.md; a d96 streaming candidate with the proven pieces (relative bias, dropout 0,
   Farnsworth, noise-only windows, real data) as one combination run plus confirmation runs; then distillation from
   our own wider model; then the beam search and MBR.
7. **M3 groundwork** as the OK1HRA data arrives: channelize, align spots, call-constrained alignment (reuse IonoSpotter's
   tools); partial CTC with wildcards in train.py.
8. **M2:** pile-up / exchange / handoff scenes in both simulators (STATION_CHANGE.md), target-pitch conditioning, a
   d256 streaming prototype once M3 provides real labels.

**Decisions for the user:** the word-gate default; install onnxruntime-gpu for GPU timing of the external models (or
CPU only); a container for cw-nn (or skip); M2's automation scope; an hour or two of human checking for M3's
validation set; the CODEX diversity-oracle fix; commit and push.
