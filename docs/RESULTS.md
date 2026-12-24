# Results

Training runs of the DeepCW v2 narrow architecture (`subnoise/model.py`, 199k parameters, the same graph as
e04's `model_narrow.onnx`) on our simulator, scored against e04's own weights. Logs and checkpoints are in
`runs/` and `checkpoints/`, which are not in git; this file keeps the numbers.

## Method

- **Bench:** `scripts/eval_bench.py`, SDRIAK's cw_bench condition grid in Python (`subnoise/eval/`), 30 overs a
  point, 8 groups, 68 conditions. Payload CER with a free alignment; the figure of merit is the SNR500 where it
  falls to 10 % (lower is better), plus the CER at the top SNR ("floor"). With e04's weights it reproduces
  SDRIAK's baseline (`engine/experiments/cw_bench/baselines/`) within ±0.4 dB in AWGN and ±1 dB under fading.
- **Decoding:** two sets, compared only within a set. **Splice set** (run2 … run4long): the plain splice of
  6 s windows (left context 1 s, guard 2 s, step 3 s). **Stitcher set** (run5a, run5b and the references
  re-scored as `*_st`): e04's posterior stitcher at the same setting (`subnoise/eval/stitch.py`, the eval
  default since run5), including upstream's 2.01 s word-gap rule. Slow-speed rows (10–12 WPM) are distorted in
  both sets (1 s left context; the word-gap rule), see "Findings".
- **Training:** 12 s windows, batch 64, AdamW 1e-3 cosine, 150k steps (~2 h on an RTX 3050 with the C++
  simulator), curriculum to full difficulty over 20k steps, checkpoint selected on the quick bench
  (`subnoise/eval/quick.py`).
- **Run-to-run variation:** 0.1–0.2 dB on the mean over all conditions (two seeds of the same setup), up to
  ~0.45 dB within one group. Differences below that need seed replicates.

## Runs

All runs: 150k steps, batch 64, the C++ simulator (`--sim cpp`) unless stated. "Quick" is the quick-bench mean
payload CER of the selected checkpoint (8 conditions, 8 overs each; noisy; splice decoding up to run4long,
stitcher from run5a, so the two groups are not comparable). Δ is the mean SNR500 difference at 10 % CER over
all 68 conditions, within its decoding set (negative = better).

| Run | Setup | Seed | Best step | Quick | Δ splice set, vs run2 | Δ stitcher set, vs run2b | Status |
|---|---|---|---|---|---|---|---|
| e04 | e04's published weights | — | — | 13.2 % | +1.26 (60 cond.) | +1.07 (60 cond.) | reference |
| smoke | old kitchen-sink sampler, Python sim | 1 | 30k | — | — | — | discarded: its validation set was broken (blanker bug) |
| run1 | Python sim, AGC 0.7/0.8 | 1 | 6k | 20.0 % | — | — | stopped at 7.4k for the C++ simulator |
| run2 | AGC 0.7 / 0.8 (benign / harsh receiver) | 1 | 150k | 5.98 % | 0 | −0.15 | best so far ("lucky seed") |
| run2b | AGC 0.7 | 3 | 144k | 6.94 % | +0.21 | 0 | typical baseline |
| run3 | no AGC | 1 | 134k | 7.17 % | +0.39 | — | |
| run3b | no AGC | 2 | 148k | 7.52 % | +0.50 | — | |
| run4long | AGC 0.7, **300k steps** | 4 | 252k | 6.97 % | +0.00 | — | |
| run5a | AGC 0.7, key-state head λ 0.2, unweighted | 1 | 126k | 6.61 % | — | +0.07 | |
| run5b | AGC 0.7, key-state λ 0.2 SNR-weighted (−10 → −4 dB) + instantaneous-SNR head λ 0.1 | 1 | 146k | 8.07 % | — | +0.45 | worse |
| run6a | as run5a + **long pauses** in training (`--pauses-prob 0.3`) | 1 | 148k | 6.90 % | — | +0.19 | no effect (+0.12 vs run5a) |
| run6b | as run6a (rerun; the first try crashed at 26k when the simulator module was rebuilt under it) | 2 | 150k | 7.35 % | — | +0.21 | no effect (+0.14 vs run5a) |
| run7 | as run5a, **dropout 0** | 1 | 118k | 6.34 % | — | −0.13 | better (−0.20 vs run5a) |
| run7b | as run7 | 2 | 146k | 6.18 % | — | −0.18 | better (−0.25 vs run5a) |
| run8 | as run5a, **width 128** (d 128, FFN 256, 764k parameters; track B) | 1 | 148k | 5.03 % | — | **−0.83** | best (−0.90 vs run5a); one seed |
| run9 | as run5a, **B1 running input normalisation** (`--input-norm running`; track B) | 1 | 146k | 6.61 % | — | +0.03 | no effect (−0.04 vs run5a) |
| run9b | as run9 | 2 | 132k | 6.54 % | — | −0.09 | no effect (−0.16 vs run5a) |

From run6a on, training computes LayerNorm in bf16 (`AutocastLayerNorm`, +7 % speed; evaluation is fp32): a
computation-only change, but a second difference against run5a. The night queues are `runs/run6.sh` and
`runs/run10.sh`; `scripts/night_report.py` writes the morning summary (`runs/night_report.md`): the noise
yardsticks (the bench's own sampling noise from run5a on other test overs, the seed spreads), each change
against run5a with a verdict only when its seeds agree beyond the noise, the pauses group and the silence-rule
sweep. Night 2026-12-23/24: the bench's own sampling noise (run5a on other test overs) is +0.01 dB on the
mean over 68 conditions and 0.37 dB per condition (SD); the two seeds of each change differ by 0.02–0.05 dB on
the mean. Verdicts use 0.2 dB.

## Conclusions so far

1. **Against e04:** equal in AWGN at 10–40 WPM (within 0.1–0.4 dB; run4long equal), better at 45 WPM (by
   2 dB) and much better under fading: ITU poor 10.7 → 6.0 dB, flat 3 Hz 20.3 → 6.9 dB, and 10–30 Hz
   flutter, where e04's floor is 26–99.9 %, read to 0.6–3.5 %.
2. **AGC as a training augmentation helps:** the two AGC runs beat the two no-AGC runs by ~0.3 dB on average,
   ~0.6 dB under fading. Evaluation and deployment have no AGC (`--agc-prob 0.7` in training only).
3. **Longer training does not:** 300k steps ≈ the best 150k run, ~0.1 dB over the typical one.
4. **A key-state auxiliary head (run5a) neither helps nor hurts CER** (+0.07 dB, within run-to-run variation):
   a free extra output whose decode-side uses (silence-based word gaps, gate, WPM) are still to be tested.
5. **The SNR-weighted variant with an SNR head (run5b) is worse** (+0.45 dB; 10 WPM −1.2 dB against −4.9,
   fading × speed +1.0 dB). It changed two things at once, so which one hurts is not known.
6. **Width 128 (run8, track B) is the largest gain so far: −0.90 dB against run5a**, largest under fading
   (−1.3 to −1.7 dB) and on texts (−1.3 dB). One seed. It costs ~3.4× the multiply-adds per frame and does not
   fit the fused kernel's fixed shape.
7. **Dropout off helps a little: −0.22 dB** (run7 −0.20, run7b −0.25; both seeds agree, just beyond the
   0.2 dB threshold). The model is small enough that dropout only slows learning.
8. **Long pauses in the training text do not help** (+0.13 dB; run6b reads worse with pauses at 12 WPM):
   the silence word-gap rule handles pauses at decode time instead. Dropped.
9. **B1 running input normalisation is neutral** (−0.10 dB, within noise): no gain, but no loss either, so
   a causal, window-independent input level is available where streaming needs one.

## Findings outside training

- **Spurious spaces before slow digits** come from e04's stitcher, not the model: its word-gap rule turns a
  blank run of ≥ 2.01 s between CTC spikes into a space, and a spike sits near a character's end, so a long
  character at 10–12 WPM trips it. With the rule at ≥ 3 s, e04 and our models read 10–12 WPM at 0.0–0.2 % CER.
- **Neither e04 nor our models emit a space across a ~2 s pause**; the rule is what covers that. Two fixes
  under test: long pauses in the training text (run6a/b; `--pauses-prob`), and a **silence-based word-gap
  rule** (`StitchCfg(gap_rule="silence")`, `eval_bench.py --gap-rule silence --silence-s 1.2`): a space where
  the key-state output says key-up for ≥ 1.2 s, so a long slow character (key-down) never trips it and a pause
  does at any speed. Smoke test, run5a, payload CER at +15 dB, 10 overs (upstream rule / no rule / silence
  1.2 s): 10 WPM 5.30 / 0.19 / 0.19 %, 12 WPM alphanumeric 2.69 / 0.17 / 0.17 %, 25 WPM with 2 s pauses
  0.00 / 2.65 / 0.19 %, 12 WPM with 3 s pauses 0.57 / 3.03 / 0.00 %. The **pauses** eval group (every third
  word gap followed by 0–8 s of silence, 12 and 25 WPM) measures this. **Threshold sweep** (run5a, run6a,
  run7; speed, text_speed and pauses groups, 20 overs): payload CER at SNR500 ≥ +10 dB falls from 0.5–0.8 %
  with e04's blank rule to 0.00–0.24 % with the silence rule at any threshold 0.8–2.0 s, and the 10 %
  crossings move by at most ±0.1 dB. The curve is flat; 1.2 s is the default.
- **Short exchanges** (the "short" group: one transmission alone in noise, no VVV, 3 s of noise before and
  8 s after: an acknowledgement such as TU/5NN/R R, a callsign, or a callsign + 5NN + serial, at 12/25/35
  WPM). Mean 10 % crossing: run8 −3.1, e04 −2.8, run5a and run7 −2.6 dB: width 128 still leads, by less
  (−0.5 dB against run5a), and e04 beats run5a on lone callsigns at 25/35 WPM by 0.5–0.8 dB. **Our models
  invent characters in the noise after a short message** (run8: VK3L → "VK3L XM", ZL1CH → "ZL1CH K"); e04
  almost never does. The strict score (`full_errors`, whole-over Levenshtein, which counts such text) puts
  the strict crossings at e04 −2.7, run7 −2.6, run8 −1.7, run5a −1.3 dB, and the strict CER at ≥ +10 dB on
  callsigns at 1–3 % for ours against ~0 for e04. Likely cause: our training messages fill the 12 s clip, so
  the models rarely see long noise after a transmission. The silence rule reduces it (run8 strict CER at
  ≥ +10 dB 3.45 → 2.75 %). All models, e04 included, read a lone "EE" as "I", and e04 and run5a read "R R"
  as "RR".
- **1 s of left context is too short for slow keying with a plain splice** (12 WPM groups: 2.6–8 % CER);
  e04's averaging stitcher recovers most of it.
- **Input scaling is irrelevant** (per-window normalisation; invariant from 1e-7 to 1e6), strong signals are
  fine to +60 dB, and noise-level changes inside a window cost only the SNR they imply. **Low-level
  quantisation** (noise below 1–2 LSB of a fixed-point stream) fails for e04 and ours alike.

## Off-air evaluation (real recordings)

`scripts/eval_offair.py` decodes the reviewed off-air clips of the cw-morse1 dataset (Hugging Face
parsimo2010/cw-morse1, 8 kHz mono, held out by recording) with each model: the pitch found automatically in 400-1000 Hz,
our front end, e04's stitcher. CER = Levenshtein / reference characters, both normalised to our 42-character
alphabet. None of these clips trained e04 or our models. "Padded" adds 1 s of each clip's own noise on both sides:
the clips are cropped at the first and last mark.

| CER | clips / chars | e04 narrow | run5a | run7 dropout 0 | run8 width 128 | run9b B1 | run12 short msgs |
|---|---|---|---|---|---|---|---|
| test (3 recordings), as cut | 5,556 / 38k | **7.9 %** | 12.7 | 15.6 | 16.4 | 10.5 | 16.1 |
| test, padded | | 8.9 % | 8.4 | 7.8 | **7.5** | 9.3 | 7.7 |
| validation (15 recordings), as cut | 5,198 / 30k | **8.0 %** | 13.2 | 15.5 | 16.4 | 10.4 | 17.4 |
| validation, padded | | 9.4 % | 8.7 | 8.6 | **7.4** | 9.8 | 7.9 |
| train split every 10th (~40 recordings), as cut | ~12.5k / 67k | **7.8 %** | 13.0 | 18.2 | 16.5 | 10.7 | 15.9 |
| train split every 10th, padded | | 9.1 % | 9.2 | 8.7 | **7.8** | 11.8 | 8.1 |

- **Padded, the simulator's ranking holds on real air**: width 128 is best (about 15-20 % fewer errors than e04),
  short messages and dropout 0 help, B1 is the weakest of ours. Weak signals (SNR250 < 10 dB, test): run8 13.9 %
  vs e04 16.4 %.
- **As cut, ours lose**: they miss the first and the last character (validation, as cut: first character wrong
  in 15-38 % of clips, last in 21-29 %, against 5 % for e04). Our training always had ≥ 50 ms of noise before the
  first mark and ≥ 150 ms after the last; e04 evidently saw tight cuts. A skimmer channel that opens when a signal
  appears starts exactly so. Fix under test: `--edge-prob` (run15_edge).
- **e04's own DeepCW standard model** (model.onnx, 3.6 M parameters, 400-1200 Hz; the adapter in
  `subnoise/eval/external.py` matches e04's decode_morse.py on 40/40 clips) is not better than narrow:
  test as cut 8.5 %, padded 9.3 %.

### Foreign decoders on the same clips

Each foreign decoder runs with its own front end and post-processing, ported from a pinned upstream commit
(`subnoise/eval/external.py`, `subnoise/eval/morseformer_port.py`; pins and file sha256s in
`subnoise/eval/external_versions.json`, `scripts/check_external_updates.py` reports upstream changes). Each adapter
passed a gate against its upstream before scoring.

| decoder (adapter spec) | architecture, size | gate | test as cut | test padded | SNR < 10 dB padded | ARRL practice |
|---|---|---|---|---|---|---|
| CWformer (`cwformer:`, web int8, streaming) | causal conformer CTC (12 × d256), ~20 M | its held-out "confirmation" set: 46 edits vs 53 published | **4.3 %** | **6.5 %** | 15.1 % | **0.2 %** |
| DeepCW v2 narrow, e04 (`onnx:`) | conformer CTC, 0.2 M | parity with e04 | 7.9 % | 8.9 % | 16.4 % | |
| DeepCW v2 standard (`deepcw:model.onnx`) | conformer CTC, 3.6 M | 40/40 clips = decode_morse.py | 8.5 % | 9.3 % | 15.6 % | 1.0 % |
| DeepCW v1 (`deepcw:` v1 model) | conformer CTC, 3.6 M, v1 pipeline | 5/5 clips = v1 decode_morse.py | 8.5 % | 9.9 % | 17.3 % | |
| DeepCW v2 web app (`deepcwapp:`) | narrow model, app's filter + segmenter | 34/40 same text as engine (expected) | 8.6 % | 9.8 % | 15.6 % | |
| DeepFist (`deepfist::live`, `::offline`) | CNN + dilated TCN, CTC, 3.3 M | ARRL: 4.6 % vs README ~7 % | live 33.1 % / offline 14.4 % | live 33.6 % / offline 16.0 % | live 57.7 % / offline 32.4 % | 4.6 % (offline) |
| morseformer (`morseformer:`, preset live) | conformer + RNN-T, 4.1 M | front end = direct filter to 1e-15; its bench texts keyed cleanly: 0.3-1.0 % vs published 0.9-1.7 % | 35.7 % | 20.8 % | 45.2 % | 28.6 % (≤ 30 WPM 2.0 %; 35 / 40 WPM 68 / 93 %) |
| CW-Former v1 (`cwnet:`, CWformer's predecessor, int8) | offline conformer CTC (12 × d256, mel), ~19.5 M | clean text exact at 20-25 WPM incl. window merging; int8 = fp32 text on 24/40 clips | running | running | | 11.5 % (5-15 WPM 22-79 %: its 8 s window merging) |
| run8 (ours, width 128) | conformer CTC, 0.76 M | | 16.4 % | 7.5 % | **13.9 %** | |

ARRL practice = the 11 current W1AW code-practice sessions (5-40 WPM, clean computer-sent audio), space-normalised
CER against ARRL's transcript; it tests speed range, not weak signals.

- **CWformer is the strongest decoder overall**, roughly half e04's errors as cut, and the candidate teacher for
  annotating real recordings. Two caveats: noise padding costs it more than any other decoder (insertions), and
  below 10 dB SNR padded our run8 beats it, so its false text on noise (characters per hour on empty band) must be
  measured before its transcripts are trusted. Its training data may include cw-morse1's "original" pack
  (7.7 % there vs 4.3 % overall, so no visible advantage).
- **No DeepCW variant beats e04's narrow model on real air**: the 3.6 M standard model, v1 and the web app's
  filter/segmenter all land at 8.5-8.6 % as cut.
- **All foreign decoders handle tight cuts** (first character wrong in about 6 % of clips); ours lose 15-43 %
  there, hence run15_edge.
- morseformer was trained on 6 s windows and repeats characters on 1-2 s clips (`73` → `7773`); on continuous
  clean 20 WPM text it copies exactly. It fails above its 16-28 WPM training range: ARRL 35 WPM 68 %, 40 WPM 93 %
  CER (30 WPM 2.9 %), while slow speeds cost little (5-13 WPM 4-7 %). Its post-release contest preset (100 Hz front-end band-pass) is available as
  `morseformer::contest`. On real air it is the weakest decoder by far, and not because of its settings or
  the short clips: every 10th test clip, padded 1 s, presets live / contest / ungated 21.7 / 19.3 / 22.4 %; padded
  3 s so that every clip fills its 6 s window, contest 20.0 % (weak signals, < 10 dB, 40 %).
- **Longer noise around a clip removes CWformer's lead** (every 10th test clip, padded 3 s per side): CWformer
  8.6 %, e04 8.8 %, run8 8.2 %; below 10 dB CWformer 18.7 % vs e04 and run8 15.3 %. Its extra errors are deleted
  characters (substitutions / deletions / insertions: CWformer 94 / 193 / 30, e04 63 / 220 / 42, run8 71 / 146 / 86),
  not false text.

**False text on no-signal audio** (`scripts/eval_falsetext.py`, 40 s segments; analysis, decisions and plan in
docs/FALSE_TEXT.md). Per hour of input: call-shaped strings / exchange-shaped tokens (5NN, 599, 2-4 digits) /
characters; then the share of segments with any output.

| source (hours) | e04 | run5a | run8 | run9b | run12 | CWformer | DeepCW v1 | DeepCW std | CW-Former v1 |
|---|---|---|---|---|---|---|---|---|---|
| real empty IQ slots (1.16) | 0 / 0 / 6; 7 % | 0 / 0.9 / 40; 26 % | 0 / 3.5 / 37; 23 % | 0 / 1.7 / 23; 16 % | 0 / 0.9 / 21; 13 % | 0 / 0 / 1; 1 % | 0 / 0 / 1; 1 % | 0 / 0 / 41; 27 % | |
| cw-morse1 noise recordings (0.56) | 0 / 0 / 18; 14 % | 0 / 16.2 / 178; 38 % | 0 / 10.8 / 90; 32 % | 0 / 10.8 / 130; 38 % | 0 / 12.6 / 97; 26 % | 0 / 0 / 23; 16 % | 0 / 0 / 2; 2 % | | 0 / 0 / 32; 28 % |
| simulator no-target scenes (0.78) | 5.1 / 0 / 226; 14 % | 6.4 / 1.3 / 292; 47 % | 0 / 2.6 / 222; 39 % | 3.9 / 1.3 / 230; 33 % | 3.9 / 0 / 189; 30 % | 1.3 / 3.9 / 351; 41 % | 1.3 / 1.3 / 176; 9 % | 0 / 0 / 157; 19 % | |

Simulator scenes by noise kind, characters per hour (10 segments each):

| kind | e04 | run5a | run8 | run9b | run12 | CWformer | DeepCW v1 | DeepCW std |
|---|---|---|---|---|---|---|---|---|
| AWGN, random receiver | 0 | 18 | 9 | 0 | 9 | 117 | 0 | 27 |
| impulses (QRN, crackle) | 108 | 81 | 36 | 90 | 54 | 90 | 0 | 9 |
| carrier | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 |
| **SSB splatter** | **0** | 711 | 765 | 684 | 585 | 54 | 0 | 0 |
| RTTY / FT8 | 1476 | 1080 | 576 | 702 | 621 | 1971 | 1224 | 1026 |
| radar | 0 | 45 | 54 | 36 | 0 | 63 | 0 | 18 |
| **power line** | **0** | 108 | 117 | 99 | 54 | 162 | 0 | 18 |

- **No decoder prints call-shaped strings on real noise.** Ours print exchange-shaped digit groups (1-16 per hour,
  e04 0) and 5-10× e04's characters on real receiver noise; run12 (short messages) and run9b are our best.
- Our specific weaknesses: **SSB splatter and power-line noise** (e04 prints nothing there); training has SSB only
  next to a signal, never alone. RTTY/FT8 tones (on/off FSK looks like keying) fool every decoder, ours least.
- Earlier small set (0.49 h): DeepCW app 10, DeepFist live 19, morseformer contest 206 characters per hour on real
  noise (95 % of segments with output).
- The key gate (stitcher `key_gate`, `ckpt@gate=G`) had no effect at 0.3/0.5/0.7 (run8 55 → 55, run9b 42 → 35 per
  hour on real noise).

**Callsigns on the test split** (`eval_offair.py` summary; 2,076 call-shaped tokens in the references): copied
exactly / wrong call-shaped strings (busted or invented) per 100 reference calls.

| | e04 | run5a | run7 | run8 | run9b | run12 | CWformer | DeepCW v1 | DeepCW app | DeepFist offline | morseformer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as cut | 94.5 % / 10.5 | 71.2 / 14.7 | 68.4 / 16.4 | 57.2 / 23.0 | 81.1 / 11.3 | 67.8 / 18.8 | 94.5 / **5.2** | 90.0 / 10.1 | 91.4 / 10.3 | 80.7 / 13.5 | 47.9 / 32.3 |
| padded 1 s | **93.3 %** / 11.0 | 91.9 / 12.5 | 92.1 / **10.1** | 92.7 / 10.9 | 90.8 / 14.1 | 92.3 / 11.0 | 92.0 / 8.9 | 88.8 / 11.0 | 91.3 / 10.7 | 79.4 / 16.8 | 69.3 / 27.2 |

- Padded, our models match e04 on calls within about 1 point; CWformer has the fewest wrong calls.

## Deployment: our weights on the fused C kernel

`python -m subnoise.export_blob <checkpoint> <out.dcwn>` writes a checkpoint of the DeepCW narrow shape as
SDRIAK's fused-kernel blob (fp32 front end, `fe*.wf`, since our models train without quantisation; the
key-state head in a free classifier column, `aux.key.*`). `engine/kernel/build.sh` builds the kernel alone
(`libdcwn.so`, C interface, `subnoise/kernel.py`); the kernel's sha256 pins apply only with verify on, as
SDRIAK loads e04. Parity, run5a: the same greedy text as PyTorch on every window and ISA (max |Δ prob|
5.4e-5), the key-down probability within 1e-4, and the same stitched text with the silence rule on 48 overs.
e04's QDQ path is unchanged (4.7e-6). One 12 s window on one i5-13400 core: AVX2 5.9 ms, SSE 11.6 ms,
generic 28 ms (PyTorch, one thread: 6.2 ms). Width-128 and B1 (two input channels) models do not fit the kernel.

## Mean Δ per group, splice set (SNR500 at 10 %, dB, against run2; negative = better)

| Run | speed | jitter | fading | fading_speed | offset | keying | text | text_speed | all |
|---|---|---|---|---|---|---|---|---|---|
| e04 | +0.05 | +0.03 | +3.18 | +4.18 | -0.45 | -0.29 | +3.84 | -0.20 | +1.26 (n=60) |
| run2b | +0.09 | +0.16 | +0.33 | +0.42 | +0.10 | +0.18 | +0.23 | +0.14 | +0.21 (n=68) |
| run3 | +0.24 | +0.25 | +0.57 | +0.86 | +0.17 | +0.33 | +0.42 | +0.20 | +0.39 (n=68) |
| run3b | +0.22 | +0.30 | +1.02 | +0.80 | +0.35 | +0.40 | +0.51 | +0.24 | +0.50 (n=68) |
| run4long | +0.01 | -0.08 | -0.06 | +0.56 | -0.19 | -0.02 | -0.14 | +0.11 | +0.00 (n=68) |

## Per condition, splice set (SNR500 at 10 % payload CER, dB; floors = CER % at the top SNR)

"—": the CER never falls to 10 %.

| Group | Condition | e04 | run2 | run2b | run3 | run3b | run4long | floors (e04, run2, run2b, run3, run3b, run4long) |
|---|---|---|---|---|---|---|---|---|
| speed | 10 WPM | -6.0 | -6.1 | -6.0 | -5.5 | -6.0 | -5.2 | 4.47 / 2.20 / 3.52 / 3.90 / 2.64 / 7.87 |
| speed | 12 WPM | -5.9 | -5.7 | -5.6 | -5.4 | -5.5 | -5.3 | 1.45 / 1.32 / 2.39 / 1.83 / 1.26 / 3.84 |
| speed | 15 WPM | -5.2 | -5.0 | -4.7 | -4.8 | -4.9 | -5.0 | 0.44 / 0.69 / 0.94 / 0.69 / 0.57 / 1.57 |
| speed | 18 WPM | -4.7 | -4.3 | -4.2 | -4.2 | -4.1 | -4.4 | 0.06 / 0.06 / 0.19 / 0.00 / 0.06 / 0.25 |
| speed | 22 WPM | -3.8 | -3.6 | -3.4 | -3.4 | -3.3 | -3.7 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.13 |
| speed | 25 WPM | -3.3 | -3.1 | -3.0 | -2.9 | -2.9 | -3.2 | 0.00 / 0.00 / 0.06 / 0.00 / 0.00 / 0.00 |
| speed | 30 WPM | -2.6 | -2.6 | -2.5 | -2.3 | -2.3 | -2.7 | 0.00 / 0.00 / 0.00 / 0.00 / 0.13 / 0.13 |
| speed | 35 WPM | -2.0 | -1.6 | -1.6 | -1.4 | -1.5 | -1.9 | 0.00 / 0.06 / 0.06 / 0.00 / 0.06 / 0.06 |
| speed | 40 WPM | -1.1 | -1.0 | -1.1 | -0.8 | -0.8 | -1.2 | 0.00 / 0.00 / 0.00 / 0.06 / 0.00 / 0.00 |
| speed | 45 WPM | +1.4 | -0.7 | -0.8 | -0.6 | -0.2 | -1.0 | 0.25 / 0.00 / 0.00 / 0.19 / 0.13 / 0.19 |
| jitter | ±0 % | -3.6 | -3.4 | -3.2 | -3.1 | -3.0 | -3.4 | 0.00 / 0.06 / 0.19 / 0.00 / 0.00 / 0.00 |
| jitter | ±3 % | -3.5 | -3.3 | -3.2 | -3.2 | -3.1 | -3.4 | 0.00 / 0.00 / 0.06 / 0.06 / 0.00 / 0.13 |
| jitter | ±6 % | -3.5 | -3.4 | -3.3 | -3.1 | -3.1 | -3.5 | 0.00 / 0.00 / 0.13 / 0.06 / 0.00 / 0.19 |
| jitter | ±10 % | -3.4 | -3.4 | -3.2 | -3.1 | -3.0 | -3.4 | 0.00 / 0.06 / 0.06 / 0.06 / 0.06 / 0.00 |
| jitter | ±15 % | -3.2 | -3.1 | -3.1 | -2.8 | -2.8 | -3.2 | 0.00 / 0.06 / 0.06 / 0.00 / 0.13 / 0.19 |
| jitter | ±20 % | -2.7 | -3.0 | -2.5 | -2.4 | -2.5 | -3.0 | 0.06 / 0.00 / 0.00 / 0.00 / 0.06 / 0.06 |
| jitter | ±30 % | -1.5 | -2.0 | -1.9 | -2.0 | -1.9 | -2.2 | 0.57 / 0.25 / 0.38 / 0.13 / 0.31 / 0.50 |
| fading | none | -3.4 | -3.3 | -3.2 | -3.2 | -3.1 | -3.4 | 0.00 / 0.06 / 0.06 / 0.06 / 0.00 / 0.19 |
| fading | itu:good | +4.9 | +4.7 | +5.3 | +4.6 | +5.8 | +4.9 | 0.06 / 0.25 / 0.06 / 0.00 / 0.13 / 0.31 |
| fading | itu:moderate | +7.7 | +5.5 | +6.1 | +5.7 | +6.6 | +5.6 | 1.32 / 0.38 / 0.38 / 0.50 / 0.38 / 0.38 |
| fading | itu:poor | +10.7 | +6.0 | +6.3 | +6.8 | +7.0 | +6.0 | 2.39 / 0.19 / 0.25 / 0.44 / 0.31 / 0.38 |
| fading | itu:lowlat | — | +6.3 | +6.3 | +6.7 | +7.1 | +5.9 | 27.31 / 0.76 / 0.76 / 0.94 / 1.32 / 0.82 |
| fading | itu:highlat | — | +5.7 | +6.4 | +6.5 | +7.0 | +5.8 | 26.05 / 0.57 / 0.63 / 0.63 / 0.76 / 1.01 |
| fading | itu:highlat-poor | — | +5.7 | +6.0 | +7.5 | +7.7 | +5.8 | 99.87 / 3.52 / 2.96 / 3.96 / 3.52 / 3.21 |
| fading | flat:0.1 | +4.1 | +4.0 | +4.3 | +4.4 | +5.1 | +4.1 | 0.25 / 0.13 / 0.06 / 0.06 / 0.00 / 0.31 |
| fading | flat:0.3 | +6.8 | +6.1 | +5.8 | +5.9 | +6.7 | +5.9 | 0.88 / 0.38 / 0.44 / 0.44 / 0.50 / 0.44 |
| fading | flat:1 | +11.2 | +6.9 | +7.2 | +7.3 | +7.4 | +6.3 | 2.45 / 0.19 / 0.19 / 0.19 / 0.25 / 0.25 |
| fading | flat:3 | +20.3 | +6.9 | +7.4 | +8.2 | +8.0 | +6.9 | 8.81 / 0.19 / 0.06 / 0.50 / 0.44 / 0.76 |
| fading | flat:10 | — | +5.7 | +6.1 | +6.5 | +7.1 | +5.6 | 25.87 / 0.57 / 0.57 / 1.20 / 1.01 / 0.69 |
| fading_speed | itu:poor, 12 WPM | +8.3 | +4.6 | +5.7 | +5.7 | +5.9 | +5.9 | 1.57 / 1.26 / 2.52 / 1.83 / 1.32 / 3.96 |
| fading_speed | flat:1, 12 WPM | +8.9 | +5.0 | +5.2 | +5.8 | +5.5 | +6.3 | 1.95 / 1.26 / 2.52 / 1.76 / 1.32 / 3.78 |
| fading_speed | flat:3, 12 WPM | +9.3 | +4.0 | +4.3 | +5.2 | +4.9 | +5.7 | 2.71 / 1.20 / 2.39 / 1.83 / 1.20 / 3.96 |
| fading_speed | itu:poor, 35 WPM | +12.2 | +7.4 | +7.6 | +8.1 | +8.0 | +7.5 | 4.59 / 0.25 / 0.44 / 0.76 / 0.69 / 0.38 |
| fading_speed | flat:1, 35 WPM | +11.7 | +8.4 | +8.7 | +8.8 | +9.0 | +7.9 | 2.89 / 0.57 / 0.57 / 0.82 / 0.63 / 0.25 |
| fading_speed | flat:3, 35 WPM | — | +9.4 | +9.8 | +10.5 | +10.3 | +8.9 | 13.59 / 1.51 / 2.33 / 2.14 / 2.58 / 1.38 |
| offset | 0 Hz | -3.3 | -3.2 | -3.1 | -3.1 | -2.9 | -3.4 | 0.11 / 0.11 / 0.00 / 0.11 / 0.00 / 0.00 |
| offset | 15 Hz | -3.5 | -3.5 | -3.3 | -3.2 | -3.0 | -3.6 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.11 |
| offset | 30 Hz | -3.8 | -3.2 | -3.2 | -3.1 | -3.0 | -3.3 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.11 |
| offset | 45 Hz | -3.8 | -3.3 | -3.4 | -3.1 | -3.1 | -3.5 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.11 |
| offset | 60 Hz | -3.7 | -2.6 | -2.2 | -2.5 | -2.0 | -2.9 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.11 |
| keying | none | -3.6 | -3.5 | -3.4 | -3.2 | -3.2 | -3.6 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.00 |
| keying | drift 0.5 Hz/s | -4.0 | -3.6 | -3.4 | -3.2 | -3.3 | -3.7 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.00 |
| keying | drift 1 Hz/s | -3.7 | -3.2 | -3.2 | -3.1 | -3.1 | -3.4 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.00 |
| keying | drift 2 Hz/s | -2.7 | -2.3 | -1.8 | -1.6 | -1.2 | -2.1 | 2.94 / 1.89 / 3.36 / 2.42 / 2.52 / 2.52 |
| keying | chirp 10 Hz, 20 ms | -3.6 | -3.4 | -3.3 | -3.0 | -3.0 | -3.4 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.00 |
| keying | chirp 30 Hz, 10 ms | -3.6 | -3.4 | -3.3 | -3.2 | -3.2 | -3.4 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 / 0.00 |
| keying | 18 → 30 WPM | -3.2 | -3.0 | -2.9 | -2.7 | -2.7 | -2.8 | 0.21 / 1.26 / 1.05 / 0.53 / 0.95 / 1.68 |
| keying | 30 → 18 WPM | -3.3 | -3.0 | -2.8 | -2.8 | -2.5 | -3.2 | 0.00 / 1.05 / 1.37 / 0.11 / 1.26 / 0.95 |
| text | letter groups 2–6, AWGN | -3.3 | -3.1 | -3.0 | -3.0 | -3.0 | -3.2 | 0.00 / 0.00 / 0.11 / 0.00 / 0.16 / 0.16 |
| text | letter groups 2–6, ITU poor | +11.5 | +6.6 | +6.8 | +6.9 | +7.2 | +6.9 | 3.19 / 0.60 / 0.55 / 0.49 / 0.49 / 0.60 |
| text | letter groups 2–6, flat 3 Hz | — | +8.8 | +8.8 | +8.8 | +9.1 | +8.4 | 12.25 / 0.16 / 0.49 / 0.66 / 0.55 / 0.82 |
| text_speed | letter groups 2–6, 12 WPM | -5.8 | -5.5 | -5.2 | -5.3 | -5.4 | -5.2 | 0.81 / 1.63 / 2.44 / 1.27 / 1.72 / 3.53 |
| text_speed | letter groups 2–6, 35 WPM | -2.1 | -1.9 | -1.8 | -1.7 | -1.5 | -2.0 | 0.00 / 0.00 / 0.00 / 0.00 / 0.09 / 0.09 |
| text | alphanumeric groups 2–6, AWGN | -3.2 | -3.1 | -2.9 | -2.9 | -3.0 | -3.1 | 0.00 / 0.00 / 0.22 / 0.11 / 0.00 / 0.22 |
| text | alphanumeric groups 2–6, ITU poor | +14.4 | +7.2 | +7.5 | +7.6 | +7.7 | +7.2 | 4.34 / 0.27 / 0.55 / 0.55 / 0.44 / 0.49 |
| text | alphanumeric groups 2–6, flat 3 Hz | — | +8.5 | +9.1 | +9.2 | +9.0 | +8.3 | 14.07 / 0.22 / 0.82 / 1.32 / 1.10 / 0.93 |
| text_speed | alphanumeric groups 2–6, 12 WPM | -5.4 | -5.4 | -5.2 | -5.2 | -5.1 | -4.8 | 2.71 / 2.53 / 3.44 / 3.80 / 2.44 / 5.88 |
| text_speed | alphanumeric groups 2–6, 35 WPM | -1.9 | -1.7 | -1.5 | -1.5 | -1.5 | -1.6 | 0.00 / 0.09 / 0.09 / 0.00 / 0.00 / 0.09 |
| text | ham exchanges, AWGN | -3.2 | -3.3 | -3.2 | -3.1 | -3.0 | -3.5 | 0.00 / 0.00 / 0.10 / 0.05 / 0.10 / 0.05 |
| text | ham exchanges, ITU poor | +11.2 | +6.4 | +6.5 | +6.4 | +6.6 | +5.7 | 2.85 / 0.31 / 0.41 / 0.41 / 0.41 / 0.41 |
| text | ham exchanges, flat 3 Hz | — | +7.2 | +7.5 | +8.4 | +8.3 | +7.0 | 10.24 / 0.05 / 0.20 / 0.66 / 0.36 / 0.20 |
| text_speed | ham exchanges, 12 WPM | -5.6 | -5.4 | -5.2 | -5.2 | -5.1 | -5.0 | 1.72 / 2.74 / 3.34 / 1.97 / 2.40 / 4.29 |
| text_speed | ham exchanges, 35 WPM | -1.8 | -1.6 | -1.6 | -1.5 | -1.4 | -1.9 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.09 |
| text | words and calls (default), AWGN | -3.5 | -3.3 | -3.2 | -3.2 | -3.1 | -3.4 | 0.00 / 0.00 / 0.06 / 0.06 / 0.00 / 0.13 |
| text | words and calls (default), ITU poor | +10.7 | +6.0 | +6.3 | +6.8 | +7.0 | +6.0 | 2.39 / 0.19 / 0.25 / 0.44 / 0.31 / 0.38 |
| text | words and calls (default), flat 3 Hz | +20.3 | +6.9 | +7.4 | +8.2 | +8.0 | +6.9 | 8.81 / 0.19 / 0.06 / 0.50 / 0.44 / 0.76 |
| text_speed | words and calls (default), 12 WPM | -5.8 | -5.7 | -5.7 | -5.4 | -5.5 | -5.5 | 1.68 / 1.47 / 2.63 / 2.31 / 1.37 / 4.31 |
| text_speed | words and calls (default), 35 WPM | -2.1 | -1.6 | -1.7 | -1.5 | -1.7 | -2.1 | 0.00 / 0.11 / 0.11 / 0.00 / 0.11 / 0.00 |

## Mean Δ per group, stitcher set (SNR500 at 10 %, dB, against run2b_st; negative = better)

| Run | speed | jitter | fading | fading_speed | offset | keying | text | text_speed | all |
|---|---|---|---|---|---|---|---|---|---|
| e04_st | -0.15 | -0.08 | +2.92 | +3.51 | -0.45 | -0.30 | +3.76 | -0.46 | +1.07 (n=60) |
| run2_st | -0.09 | -0.10 | -0.27 | -0.37 | -0.09 | -0.07 | -0.13 | -0.08 | -0.15 (n=68) |
| run5a | -0.04 | +0.03 | +0.09 | -0.04 | +0.05 | +0.06 | +0.30 | -0.04 | +0.07 (n=68) |
| run5b | +0.56 | +0.15 | +0.44 | +1.04 | +0.19 | +0.24 | +0.57 | +0.32 | +0.45 (n=68) |

## Per condition, stitcher set (SNR500 at 10 % payload CER, dB; floors = CER % at the top SNR)

"—": the CER never falls to 10 %.

| Group | Condition | e04_st | run2_st | run2b_st | run5a | run5b | floors (e04_st, run2_st, run2b_st, run5a, run5b) |
|---|---|---|---|---|---|---|---|
| speed | 10 WPM | -6.0 | -5.1 | -4.9 | -5.2 | -1.2 | 5.29 / 5.98 / 6.10 / 5.35 / 9.57 |
| speed | 12 WPM | -6.2 | -5.6 | -5.4 | -5.6 | -5.1 | 0.76 / 1.32 / 1.32 / 0.82 / 3.96 |
| speed | 15 WPM | -5.5 | -5.0 | -5.0 | -5.0 | -4.8 | 0.00 / 0.00 / 0.00 / 0.19 / 0.69 |
| speed | 18 WPM | -4.7 | -4.4 | -4.3 | -4.3 | -4.1 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 22 WPM | -3.9 | -3.8 | -3.6 | -3.7 | -3.4 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 25 WPM | -3.3 | -3.2 | -3.2 | -3.2 | -3.0 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 30 WPM | -2.7 | -2.7 | -2.7 | -2.5 | -2.4 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 35 WPM | -2.1 | -1.9 | -1.8 | -1.9 | -1.7 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 40 WPM | -1.1 | -1.1 | -1.1 | -1.0 | -0.9 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| speed | 45 WPM | +1.2 | -0.8 | -0.7 | -0.6 | -0.5 | 0.13 / 0.00 / 0.00 / 0.00 / 0.13 |
| jitter | ±0 % | -3.6 | -3.4 | -3.4 | -3.2 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| jitter | ±3 % | -3.6 | -3.5 | -3.4 | -3.4 | -3.3 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| jitter | ±6 % | -3.5 | -3.4 | -3.3 | -3.3 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| jitter | ±10 % | -3.6 | -3.5 | -3.4 | -3.3 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| jitter | ±15 % | -3.3 | -3.1 | -3.1 | -3.0 | -2.9 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| jitter | ±20 % | -2.8 | -3.0 | -2.8 | -2.8 | -2.6 | 0.00 / 0.00 / 0.00 / 0.00 / 0.06 |
| jitter | ±30 % | -1.7 | -2.2 | -2.0 | -2.2 | -1.9 | 0.31 / 0.00 / 0.19 / 0.06 / 0.19 |
| fading | none | -3.5 | -3.4 | -3.4 | -3.3 | -3.3 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| fading | itu:good | +4.8 | +4.5 | +5.2 | +4.8 | +5.3 | 0.06 / 0.13 / 0.06 / 0.13 / 0.13 |
| fading | itu:moderate | +7.9 | +5.4 | +6.2 | +5.7 | +5.9 | 1.13 / 0.31 / 0.31 / 0.31 / 0.13 |
| fading | itu:poor | +10.8 | +5.9 | +6.2 | +6.2 | +7.0 | 2.71 / 0.06 / 0.19 / 0.06 / 0.19 |
| fading | itu:lowlat | — | +5.7 | +6.0 | +6.5 | +6.4 | 27.56 / 0.38 / 0.50 / 0.76 / 0.69 |
| fading | itu:highlat | — | +5.5 | +6.0 | +5.9 | +6.0 | 25.30 / 0.38 / 0.25 / 0.50 / 0.31 |
| fading | itu:highlat-poor | — | +5.5 | +5.6 | +5.9 | +6.7 | 100.00 / 1.64 / 1.38 / 1.76 / 2.08 |
| fading | flat:0.1 | +3.8 | +4.0 | +4.5 | +4.4 | +4.8 | 0.19 / 0.06 / 0.00 / 0.06 / 0.13 |
| fading | flat:0.3 | +6.6 | +6.0 | +5.8 | +5.7 | +6.4 | 0.94 / 0.31 / 0.31 / 0.38 / 0.25 |
| fading | flat:1 | +11.5 | +6.8 | +6.7 | +7.0 | +7.4 | 2.52 / 0.06 / 0.06 / 0.13 / 0.19 |
| fading | flat:3 | +19.9 | +7.1 | +7.2 | +8.1 | +8.4 | 8.81 / 0.19 / 0.06 / 0.50 / 0.44 |
| fading | flat:10 | — | +5.5 | +5.7 | +6.0 | +6.1 | 25.30 / 0.50 / 0.50 / 0.88 / 0.50 |
| fading_speed | itu:poor, 12 WPM | +7.8 | +4.8 | +5.5 | +5.0 | +7.0 | 0.94 / 1.26 / 1.45 / 1.13 / 3.90 |
| fading_speed | flat:1, 12 WPM | +8.2 | +5.1 | +5.3 | +5.1 | +6.9 | 1.32 / 1.38 / 1.45 / 0.94 / 3.90 |
| fading_speed | flat:3, 12 WPM | +9.2 | +4.4 | +4.5 | +4.4 | +6.0 | 2.14 / 1.45 / 1.38 / 0.88 / 3.96 |
| fading_speed | itu:poor, 35 WPM | +12.3 | +7.3 | +7.9 | +7.8 | +8.4 | 4.22 / 0.19 / 0.44 / 0.38 / 0.38 |
| fading_speed | flat:1, 35 WPM | +11.7 | +8.3 | +8.5 | +8.6 | +8.8 | 2.96 / 0.31 / 0.63 / 0.38 / 0.38 |
| fading_speed | flat:3, 35 WPM | — | +9.4 | +9.9 | +10.6 | +10.8 | 14.47 / 1.32 / 2.20 / 2.14 / 2.58 |
| offset | 0 Hz | -3.4 | -3.2 | -3.2 | -3.3 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| offset | 15 Hz | -3.6 | -3.5 | -3.5 | -3.5 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| offset | 30 Hz | -3.7 | -3.4 | -3.3 | -3.2 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| offset | 45 Hz | -3.6 | -3.4 | -3.4 | -3.3 | -3.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| offset | 60 Hz | -3.7 | -2.8 | -2.5 | -2.2 | -2.2 | 0.00 / 0.00 / 0.00 / 0.00 / 0.11 |
| keying | none | -3.7 | -3.6 | -3.6 | -3.6 | -3.4 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| keying | drift 0.5 Hz/s | -4.0 | -3.7 | -3.5 | -3.5 | -3.3 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| keying | drift 1 Hz/s | -3.8 | -3.4 | -3.2 | -3.3 | -3.1 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| keying | drift 2 Hz/s | -2.7 | -2.4 | -2.3 | -2.2 | -1.8 | 3.15 / 0.84 / 1.47 / 0.84 / 2.42 |
| keying | chirp 10 Hz, 20 ms | -3.7 | -3.4 | -3.4 | -3.2 | -3.1 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| keying | chirp 30 Hz, 10 ms | -3.8 | -3.5 | -3.5 | -3.3 | -3.0 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| keying | 18 → 30 WPM | -3.2 | -3.1 | -3.1 | -3.1 | -3.0 | 0.00 / 0.00 / 0.00 / 0.11 / 0.00 |
| keying | 30 → 18 WPM | -3.4 | -3.2 | -3.1 | -3.1 | -3.1 | 0.00 / 0.00 / 0.21 / 0.00 / 0.00 |
| text | letter groups 2–6, AWGN | -3.3 | -3.2 | -3.1 | -3.1 | -3.0 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | letter groups 2–6, ITU poor | +11.7 | +6.3 | +6.6 | +6.8 | +7.0 | 3.41 / 0.60 / 0.55 / 0.38 / 0.49 |
| text | letter groups 2–6, flat 3 Hz | — | +8.6 | +8.3 | +9.2 | +9.4 | 12.09 / 0.05 / 0.33 / 0.99 / 0.66 |
| text_speed | letter groups 2–6, 12 WPM | -6.1 | -5.4 | -5.4 | -5.5 | -5.3 | 0.00 / 0.18 / 0.09 / 0.36 / 1.36 |
| text_speed | letter groups 2–6, 35 WPM | -2.0 | -1.8 | -1.9 | -1.9 | -1.6 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | alphanumeric groups 2–6, AWGN | -3.3 | -3.1 | -3.0 | -3.0 | -2.9 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | alphanumeric groups 2–6, ITU poor | +14.5 | +7.1 | +7.3 | +7.4 | +7.6 | 4.45 / 0.27 / 0.44 / 0.33 / 0.38 |
| text | alphanumeric groups 2–6, flat 3 Hz | — | +8.4 | +8.8 | +8.9 | +9.5 | 14.07 / 0.16 / 0.60 / 1.26 / 0.93 |
| text_speed | alphanumeric groups 2–6, 12 WPM | -6.0 | -5.2 | -5.1 | -5.2 | -4.1 | 2.17 / 2.62 / 3.16 / 2.89 / 6.33 |
| text_speed | alphanumeric groups 2–6, 35 WPM | -1.9 | -1.7 | -1.6 | -1.6 | -1.4 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | ham exchanges, AWGN | -3.3 | -3.3 | -3.2 | -3.0 | -3.0 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | ham exchanges, ITU poor | +11.0 | +6.0 | +6.2 | +6.3 | +6.8 | 2.96 / 0.46 / 0.36 / 0.25 / 0.36 |
| text | ham exchanges, flat 3 Hz | — | +7.3 | +7.4 | +8.3 | +8.5 | 10.14 / 0.05 / 0.05 / 0.36 / 0.31 |
| text_speed | ham exchanges, 12 WPM | -6.1 | -5.7 | -5.4 | -5.6 | -5.2 | 0.51 / 0.86 / 0.94 / 0.69 / 2.83 |
| text_speed | ham exchanges, 35 WPM | -1.7 | -1.8 | -1.8 | -1.6 | -1.5 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | words and calls (default), AWGN | -3.6 | -3.5 | -3.4 | -3.4 | -3.3 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
| text | words and calls (default), ITU poor | +10.8 | +5.9 | +6.2 | +6.2 | +7.0 | 2.71 / 0.06 / 0.19 / 0.06 / 0.19 |
| text | words and calls (default), flat 3 Hz | +19.9 | +7.1 | +7.2 | +8.1 | +8.4 | 8.81 / 0.19 / 0.06 / 0.50 / 0.44 |
| text_speed | words and calls (default), 12 WPM | -6.3 | -5.7 | -5.5 | -5.7 | -5.1 | 0.53 / 1.05 / 1.05 / 0.63 / 4.42 |
| text_speed | words and calls (default), 35 WPM | -2.1 | -1.9 | -1.8 | -2.0 | -1.8 | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 |
