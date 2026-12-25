# Foreign CW decoders: how they work, how we run them, what we learned

Status 2026-12-24. Scores are in docs/RESULTS.md ("Foreign decoders on the same clips", "False text"). Pins and
file sha256s: `subnoise/eval/external_versions.json`; `scripts/check_external_updates.py` reports upstream changes.

## How they are integrated

- **No third-party code runs.** ONNX graphs run in our process (onnxruntime); PyTorch checkpoints load with
  `torch.load(weights_only=True)` into our re-implementation of the network; every front end and decoding loop
  is ported by reading the pinned source. Downloads live under `/mnt/data/subnoise/models` (not in git), each in
  its own directory; `.pkl` files are never unpickled.
- Each adapter passed a **gate** against its upstream before scoring (identical text, or the project's published
  numbers). Adapter specs for `scripts/eval_offair.py` / `scripts/eval_falsetext.py`:

| spec | decoder | gate |
|---|---|---|
| `deepcw:<onnx>[:native\|tuned][:L,G,S]` | DeepCW v2 engine (model.onnx / model_narrow.onnx), or v1 (meta "log1p": v1's own pipeline) | 40/40 clips = decode_morse.py (v2); 5/5 = v1's decode_morse.py |
| `deepcwapp:<onnx>[:width][:pitch]` | DeepCW web app normal mode (9600 Hz STFT, click/bandwidth shift, streaming segmenter) | 34/40 same text as the engine (expected differences) |
| `cwformer:[dir]` | CWformer field v5 web int8 receiver | held-out "confirmation" set: 46 edits vs 53 published |
| `deepfist::live\|offline` | DeepFist exp27 (tci_decode live loop / eval_real_session offline) | ARRL practice 4.6 % vs README ~7 % |
| `cwnet:[dir][:int8\|fp32]` | CW-Former v1 (parsimo2010/CWNet afdee4e, MIT; CWformer's synthetic-only predecessor): 16 kHz log-mel, 8 s windows every 4 s, greedy CTC, word-overlap merging | clean keyed text exact at 20-25 WPM; int8 vs fp32 same text on 24/40 real clips |
| `encse:[ckpt]` | encse/morse-decoder (MIT): 4 dense layers + one-way LSTM 256 on the raw 8 kHz power spectrum, element CTC (dit, dah, end of character, end of word) → Morse table with prosigns | clean keyed text exact; its reference QSO coherent |
| `gocw:[model.bin]` | bigsk05 cw-train / gocw (Apache): 95k CNN + bidirectional GRU key-state probability, Otsu threshold + dit estimate + duration rules | golden.bin: 6/6 clips identical text, probabilities within 7e-7 |
| `takahashi:[repo]` | Takahashi-Kenji/cw-decoder (MIT): 64-band log-mel + CNN + BiLSTM 2 x 256, CTC over Morse-pattern tokens (Latin and Wabun tables), word-break bias −1.0 | web golden: token ids identical, confidences within 7e-7 |
| `local:cho45:Cho45` | cho45/morse-decoder-2026 (no licence: adapter outside git): streaming conformer 6 x d128 with PCEN, 14 bins 594-797 Hz at 16 kHz, prosign tokens | approximate: clean keyed text exact |
| `local:elmr:ELMR` | elmr-dev/morse (files AGPL; adapter outside git): 4-channel DSP envelope (band-pass Hilbert, TKEO, 48/200 ms matched filters), CNN-TCN-BiGRU, 16 s window, entropy gate; **no space output** | DSP fixtures: envelopes identical (10 clips); decodes match |
| `morseformer:[ckpt][:live\|contest\|contest064\|conservative\|raw]` | morseformer v0.6.4 RNN-T (port: `subnoise/eval/morseformer_port.py`) | its bench texts 0.3-1.0 % vs published 0.9-1.7 % |

## CWformer vs DeepCW v2 narrow

| | CWformer (field v5, the int8 ONNX we run) | DeepCW v2 narrow (e04) |
|---|---|---|
| Job | Copies one station from receiver audio; finds and follows the signal in the passband itself | Decodes one channelizer channel; an external channelizer centres each signal, many cheap instances in parallel (a skimmer) |
| Input | Raw mono 8 kHz audio, normalised, blocks of 1,392 samples every 960 (120 ms) | 3 STFT bins (12.5 Hz apart) around the channel's tone, 3,200 Hz, 15 ms hop |
| Front end | In the graph: 12 centred spectra per step with 3 Hann apertures (multi-resolution); level, receiver-band and carrier state carried between steps | Fixed: log1p magnitudes, per-window 90th-percentile normalisation, 8-bit quantised |
| Body | Causal sub-sampling to 50 frames/s (20 ms); 12 causal conformer blocks, d 256, 4 heads, conv kernel 63, rotary positions, attention cache 250 frames (5 s) | 2× stride to 33 frames/s (30 ms); 3 conformer blocks, d 64, 4 heads, FFN 128; bidirectional within the window |
| Size | ~20 M parameters (34 MB int8, 81 MB fp32) | 0.2 M |
| Output | CTC, 65 classes incl. prosigns as single symbols (`<AR> <BT> <KN> <SK> <AS> <HH>`…); an auxiliary spelling head | CTC, 42 classes (letters, digits, a few punctuation, space) |
| Decoding | Streaming greedy CTC, no windows or stitching; trained to hold prefix-ambiguous characters (E/I/S/H/5) until the letter gap; p95 latency 335 ms | Overlapping windows (6-12 s; L/G/S 1/2/3 s), posterior averaging, greedy CTC, 2 s blank-run word-gap rule; latency a few seconds |
| Training | Synthetic curriculum with 1-4 operators in sequence on one channel (biased to similar pitch/speed/key); developed on cw-morse1 references (contamination risk) | Synthetic; data unpublished |
| Real air (cw-morse1 test) | best as cut (4.3 %), no false text on noise; more deletions in long noise and weak signals | 7.9 % as cut, ~10 false characters/hour |

**Compute** (estimate from layer sizes): CWformer ~21 M multiply-adds per 20 ms frame ≈ 1 G per second of audio;
its own measurement int8 single-thread RTF 0.070 (~7 % of a desktop core per stream). DeepCW narrow 0.27 M per
30 ms frame ≈ 9 M/s (18 M with the stitcher); on SDRIAK's fused kernel 0.41 ms per channel-second. Roughly 60× the
arithmetic and ~170× the CPU time. A contest peak of ~2,000 keyed channels: DeepCW narrow ~0.8 core, CWformer on
the order of 140 cores. CWformer suits a single-station receiver or the slow annotator, not the skimmer engine.

## CWformer on unseen audio: the simulator's bench (`scripts/eval_bench_audio.py`, `runs/eval/cwf_bench.md`)

The eval bench's overs (simulated, so no foreign decoder can have trained on them), 4 overs a point, SNR every
2 dB in [−12, 12], CWformer through a 450 Hz receiver filter; SNR500 at 10 % payload CER (lower is better):

| group mean (conditions reached by all) | e04 | run8 | CWformer |
|---|---|---|---|
| speed, AWGN (10) | −3.38 | **−3.87** | −0.97 |
| fading (5 reached by all: none, ITU good/moderate, flat 0.1/0.3 Hz) | 4.18 | **2.97** | 5.76 |
| text, AWGN (4) | −3.26 | **−3.47** | −1.07 |
| short messages (7) | −3.04 | −2.71 | −0.61 |

- In AWGN CWformer needs about **2.4 dB more** than e04 and 2.9 dB more than run8; in faster fading (ITU poor,
  low/high latitude, flat 1-10 Hz) it never reaches 10 % CER below +12 dB, where run8 does at about +5 dB.
- So its lead on cw-morse1 (4.3 % as cut vs e04 7.9 %) **does not transfer** to our simulator. Two explanations,
  probably both: CWformer was developed on cw-morse1's references (its synthetic-only predecessor CW-Former v1
  scores ~40 % there), and our simulator differs from real air (fists, receivers, interference CWformer may handle
  better; fading statistics it may never have trained on). Only independent real data decides: OK1HRA's
  recordings checked against CW Skimmer and RBN.
- **Its training data** (manifests `benchmarks/field5/*-training-audio.json`, capture hashes = cw-morse1 source
  ids): **34 of cw-morse1's 36 train recordings, none of its 3 test recordings**, 2 of 15 validation recordings
  (the two shared with train) and both guard recordings. So its test-split lead is not contamination but training on
  real audio from the same receivers and contributors (what our Stage A does). Its repository documents the training
  in detail (docs/field-decoder.md, docs/field-v3-design.md, benchmarks/field5/*.md): majority-real batches with
  15-35 % synthetic replay, real clips with added real receiver noise (−3.5 to +9 dB), pitch translation, level
  attenuation, noise-only negatives, a synthetic generator calibrated to measured real timing/levels/fading,
  partial CTC for unreviewed neighbours, weight averaging; auxiliary training losses: element-level CTC (dit, dah,
  letter and word gaps), keying state every 10 ms + pitch (17 Hz Gaussian target), contrastive space supervision;
  an optional spelling head (character posterior from predicted dit/dah decisions and length). Its frame-level
  distillation into a compact model "was not competitive".
- For distillation (REAL_DATA_TRAINING.md): CWformer is not a uniformly better teacher; on weak and fading signals
  our own model is better. Use its labels only where it is confident and agrees with an independent decoder.

## Lessons per decoder

- **CWformer**: the strongest and cleanest (0 false characters/hour); its lead shrinks when clips carry long noise
  (deletions, not insertions). **It needs CW-filtered receiver audio:** with white noise filling an open 0-1.6 kHz
  band it fails up to +6 dB SNR500 and becomes level-sensitive; through a 450 Hz filter around the tone it copies a
  25 WPM over at 0 dB. Feed it a filtered channel (teacher use, deployment). Teacher candidate; check its contamination (cw-morse1 "original" pack) and use
  held-out recordings only.
- **DeepCW v1 / standard / web app**: none beats e04's narrow model on real air (8.5-8.6 % as cut).
- **DeepFist** (CNN + dilated TCN, 3.3 M, GPL): its keying squelch and conditioner (AGC, tone lock, 90 Hz
  filter); live 33 %, offline 14-16 % on the test split; ARRL 4.6 %.
- **morseformer** (conformer + RNN-T, 4.1 M, Apache): fails above its 16-28 WPM training range (ARRL 35/40 WPM:
  68/93 % CER), weakest on real air (20.8 % padded), false text in 95 % of noise segments. Its post-release contest
  preset uses a 100 Hz front-end filter. Not a teacher candidate.
- **CW-Former v1** (parsimo2010/CWNet, March-April 2026, MIT): CWformer's own predecessor, trained only on
  synthetic audio months before cw-morse1, so an uncontaminated check of how much of CWformer's lead on cw-morse1
  is architecture/training vs having developed on its references. Offline (non-causal) conformer on a 40-bin mel
  spectrogram (16 kHz, 200-1400 Hz), 8 s windows every 4 s merged by word overlap; that merging fails at slow speed
  (ARRL 5-15 WPM 22-79 % CER, 20-40 WPM 0.9-7 %). The repository snapshot before cleanup (2730403) also holds an
  event-based transformer, a hybrid decoder, a classical probabilistic-timing decoder with beam search + LM, a
  57 KB design document on keying styles, and the three noise recordings cw-morse1 later published.
- **Arsenic-er/cwformer**: an unrelated project with the same name (a text-level QSO-semantics classifier for a
  game, "all rights reserved"); nothing to integrate.
- **morsedesk**: evaluated, not integrated (docs/DECODING_POLICY.md).
