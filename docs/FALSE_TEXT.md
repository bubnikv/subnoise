# False text: what a decoder prints when nothing was sent

Status 2026-12-24. Results tables live in docs/RESULTS.md ("False text on no-signal audio"); this note holds the
analysis, the decisions and the plan.

## Decision (user, 2026-12-24)

- **Target: e04's (DeepCW v2 narrow's) spurious rate first**, about 10 false characters per hour of noise. The
  remaining lone characters are acceptable: a downstream callsign model / spot filter removes them.
- **Main metric: false call-shaped strings and exchange tokens** (reports 5NN/599, zones, serials) per hour of
  no-signal audio. Characters per hour and the share of segments with any output come second.
- Runs that change false text are judged on that metric next to the bench and real-air CER. (run6, long pauses,
  was dropped on bench CER alone; nobody measured false text.)

## Measurement: `scripts/eval_falsetext.py`

40 s segments, decoded exactly as `scripts/eval_offair.py` decodes a clip (pitch = strongest peak in 400-1000 Hz,
which in noise is a random one; our models through decode_wav's front end and e04's stitcher; foreign decoders
through their adapters):

- **sim**: the simulator's no-target scenes (ground truth), one noise kind each: none (AWGN through a random
  receiver filter, half with AGC), impulses (QRN, crackle), carriers, SSB splatter, RTTY/FT8, radar, power line;
- **awgn450 / awgnwide**: white noise through the clips' 450 Hz receiver filter, and flat 0-4 kHz;
- **real**: receiver noise from cw-morse1's held-out IQ masters (HDSDR 14046 kHz 2026-12-06, KC2LRC 2017-08-21),
  frequency slots where the dataset found no candidate window within ±400 Hz, rendered like the clips. Weak
  signals the dataset missed can remain, so real counts are an upper bound ("real-unflagged" drops segments where
  two decoders print the same 3 characters). `--check-direction` verifies the IQ orientation on known clips.

Metrics: call-shaped tokens (`CALL_RE`), exchange tokens (`EXCH_RE`), characters, share of segments with output.

## Results (tables in docs/RESULTS.md)

- 3.2 h set (`runs/falsetext/v2`) and cw-morse1's noise recordings (`runs/falsetext/noiserec`, `--noiserec`): no
  decoder prints call-shaped strings on real noise; **ours print exchange-shaped digit groups (1-16 per hour,
  e04 0)** and 5-10× e04's characters (noise recordings: e04 18, run8 90, run5a 178 per hour).
- Simulator scenes by noise kind: **SSB splatter (ours 585-765 per hour, e04 0) and power-line noise (ours ~100,
  e04 0)** are our specific weaknesses; RTTY/FT8 fools every decoder (ours least). Training has SSB only next to a
  signal, never alone.

### First small set (0.49 h)

- Characters per hour on real receiver noise: CWformer 0, DeepCW v1 0, e04 10, DeepCW app 10, DeepCW standard 16,
  DeepFist 19, run12 26, run9b 42, run8 55, run5a 80, morseformer 206.
- **No decoder printed a call-shaped string on noise.** Only run8 printed exchange-shaped tokens (digit pairs,
  ~6 per hour). Our false text is mostly lone short characters (E, T, I, digits).
- One of 48 "empty" real slots probably held a weak real signal (run8 `0 1 6 5 96 1149`, run12 `0 1 AZ 2 53`);
  without it run8 is about 23 per hour. The set is small: counts of a few characters.
- **run12** (run5a + `--short-prob 0.3`: single short messages with noise around them) cut real false text from 80
  to 26 per hour: the strongest evidence that noise exposure in training is the lever.
- **Key gate** (stitcher option `key_gate`: drop a character unless the key-state output reached the threshold in
  the 0.5 s before its CTC spike; `name=ckpt@gate=0.5` in the evaluators): no effect at 0.3/0.5/0.7 (run8 55 → 55,
  run9b 42 → 35). The key head and the CTC head share the network; a noise burst that fools one fools both. Kept,
  off by default.

## Decode-time confidence gates (2026-12-24 evening)

Stitcher options, off by default (`StitchCfg.char_gate`, `word_gate`; evaluators `ckpt@cgate=C` / `@wgate=W`;
`eval_bench.py --word-gate W`; tests in tests/test_gates.py):

- **char_gate**: drop a character unless its own averaged CTC posterior reaches C somewhere in its span. Removes
  false text but also uncertain characters inside real words: run8 at 0.5 on every 5th padded test clip: CER
  6.9 → 8.4 %, callsigns 94.4 → 89.2 %, false text on the noise recordings 90 → 5 per hour.
- **word_gate**: drop a whole word (characters between spaces in one take) unless at least one of its characters
  reaches W. False text is mostly lone characters, real words have confident characters:

| every 5th padded test clip (1,111) and real noise | run8 | run8 wgate 0.5 | **run8 wgate 0.7** | e04 | e04 wgate 0.7 | run12 wgate 0.7 |
|---|---|---|---|---|---|---|
| CER | 6.9 % | 7.3 % | **7.6 %** | 8.8 % | 9.6 % | 8.4 % |
| CER, SNR < 10 dB | 13.6 % | 14.0 % | 15.0 % | 16.4 % | 18.6 % | 17.1 % |
| callsigns copied / wrong per 100 | 94.4 / 9.6 | 94.4 / 9.6 | **94.1 / 9.6** | 94.1 / 10.5 | 94.1 / 10.5 | 93.6 / 8.6 |
| false chars/h, noise recordings | 90 | 9 | **0** | 18 | 4 | 2 |
| false chars/h, real empty IQ slots | 34 | 1 | **0** | 5 | 0 | 2 |
| exchange-shaped tokens/h, noise recordings | 10.8 | 1.8 | **0** | 0 | 0 | 0 |

  With word gate 0.7, run8 is at or better than e04 (ungated) on every test-split metric. The threshold was picked
  on the test split; the checks on data it was not chosen on:

| check | run8 | run8 wgate 0.5 | run8 wgate 0.7 | e04 |
|---|---|---|---|---|
| validation, every 3rd padded clip (1,733): CER | 7.3 % | 7.7 % | 8.4 % | 8.9 % |
| validation: CER, SNR < 10 dB | 10.8 % | 12.6 % | 14.3 % | 12.8 % |
| validation: callsigns copied / wrong per 100 | 87.4 / 10.8 | 87.4 / 10.8 | 87.4 / 10.5 | 88.4 / 9.4 |
| synthetic bench, mean Δ SNR500 at 10 % CER vs run8 (80 conditions) | 0 | +0.11 dB | +0.32 dB | (run8 is ~2 dB better than e04) |
| bench: fading / fast fading | 0 | +0.19 / +0.30 | +0.53 / +0.72 | |

- **Gate 0.5 is the balanced setting**: false text below e04's (noise recordings 9 vs 18 characters per hour; real
  empty slots 1 vs 5; exchange-shaped tokens 1.8 vs 0 per hour), costing about 0.4 points of CER on real clips and
  0.1 dB on the bench, still better than e04 everywhere. **Gate 0.7** removes all false text but costs weak signals
  (validation < 10 dB above e04's; bench +0.3 dB, +0.5-0.7 dB in fading). Training fixes (plan below) should
  recover the cost; until then the gate is a deployment option (choice of default pending with the user).
- **Single-character words are legitimate in CW** (user, 2026-12-25): K ends a transmission and invites a reply, R
  acknowledges, E E ("dit dit") closes a contact, and contest exchanges use cut numbers (T = 0, N = 9, A = 1,
  U = 2, E = 5, G = 7, D = 8), e.g. `TU 5NN AE K` ([morsecode.world](https://morsecode.world/qso-formats.html),
  [KB6NU](https://www.kb6nu.com/cw-geeks-no-nonsense-guide-to-having-fun-with-morse-code-prosigns/),
  [Long Island CW Club](https://longislandcwclub.org/wp-content/uploads/2025/03/Cut-Numbers.txt)). In the cw-morse1
  test references 30 % of words are single characters (K 69, N 65, E 48, T 35, …; some are fragments of cut clips).
  The plain word gate drops some of them (run8 copies 66.2 % ungated, 64.8 % at 0.5, 63.6 % at 0.7).
- **Context-aware word gate** (`word_gate_ctx_s`, `@wctx=S`, `eval_bench.py --word-gate-ctx S`): an unconfident word
  is kept when a confident character lies within S seconds before or after it; such tokens sit next to the rest of
  a transmission, false text in noise is isolated. run8, every 5th padded test clip:

| run8 | no gate | wgate 0.7 | **wgate 0.7 + 3 s** | wgate 0.7 + 5 s | e04 |
|---|---|---|---|---|---|
| CER / < 10 dB | 6.9 / 13.6 % | 7.6 / 15.0 % | **7.1 / 14.0 %** | 7.0 / 14.0 % | 8.8 / 16.4 % |
| callsigns copied | 94.4 % | 94.1 % | **94.4 %** | 94.4 % | 94.1 % |
| single-character words copied | 66.2 % | 63.6 % | **66.0 %** | 66.2 % | 40.9 % |
| false chars/h, noise recordings / real slots | 90 / 34 | 0 / 0 | **2 / 0** | 2 / 0 | 18 / 5 |
| exchange-shaped tokens/h | 10.8 | 0 | **0** | 0 | 0 |

  Confirmed on data the threshold was not chosen on: validation (every 3rd padded clip) CER 7.6 % (run8 7.3 %,
  plain gate 0.7 8.4 %, e04 8.9 %), < 10 dB 11.6 % (10.8 / 14.3 / 12.8 %), callsigns unchanged; synthetic bench
  **+0.03 dB** mean over 89 conditions vs run8 (short group +0.18 dB), and the strict short-group score (counting
  false text around short messages, ≥ +10 dB) improves 2.36 → 1.88 %. **Recommended default: word gate 0.7 with
  3 s context** (user's decision pending).
- The key gate (key-state head) had no effect (see above): the heads share the network.

## CWformer is level-sensitive (adapter finding)

On the simulator's bench audio (white noise filling 0-1.6 kHz) CWformer copies perfectly at noise RMS 0.001-0.01
and degrades from 0.03 (15 WPM, +12 dB: 0 % → 46 % CER), although signal peaks stay below 0.1, so it is not
overdrive; its level/band state seems to assume quiet input. On cw-morse1's real clips (450 Hz receiver filter) the
level hardly matters (as they come, noise floor ~0.06: 6.6 %; scaled to 0.03: 7.1 %; 0.01: 8.0 %), and its false
text on real noise is the same at RMS 0.05 and 0.003 (15 vs 17 characters per hour on 0.87 h). So its real-air
results stand. **The cause is the missing receiver filter:** through a 450 Hz CW filter around the tone (as the
clips have) the level dependence disappears and CWformer copies a 25 WPM bench over perfectly at 0 dB (37 % CER
at −3 dB); unfiltered it fails up to +6 dB. `scripts/eval_bench_audio.py` therefore feeds adapters through a 450 Hz
filter at noise RMS 0.003 (the first, unfiltered run is kept as `runs/eval/cwf_bench_openband.md`).

## Why our models print text on noise (mechanisms, most blamed first)

1. **Training rarely shows long noise.** Only 4 % of training windows are empty (`P_EMPTY = 0.04`); otherwise the
   signal starts 0.05-2 s into the window and runs nearly to its end, so perhaps 10-20 % of frames are noise, in
   short stretches next to a signal. A real channel is mostly noise (between overs, after a station stops, in deep
   fades).
2. **We teach guessing.** Training SNR goes down to −12 dB in 500 Hz, and fading makes deep fades, yet the label
   keeps every character, even physically inaudible ones. The CTC loss then rewards producing some character from
   noise-like input; E and T (one mark) are the cheapest guesses.
3. **Per-window normalisation** (e04's front end: each window scaled to its 90th percentile) lifts pure noise
   until its peaks look like marks. e04 has it too and stays low, so a contributing factor; B1 running
   normalisation with a gain channel (run9b) helps a little.
4. **The auxiliary heads are not independent detectors** (the key gate's failure above).
5. **Our metrics did not punish it**: the bench scores CER on overs; text in noise outside a message barely counts
   (except the "short" group's strict score).

## Plan (one change per run, each judged on call/report-shaped strings, characters/hour, bench, real-air CER)

1. **Measure properly** (running): the 3.2 h set; add the strict short-group score and weak-signal CER beside it.
2. **Free decode-time tests**: a gate on the CTC spike's own posterior; a gate on the SNR head.
3. **Training runs**:
   - (a) more noise: empty / noise-only windows 4 % → ~20 %, empty windows with every noise kind, weighted toward
     our measured weaknesses (SSB splatter, power line, impulses; RTTY/FT8 too), on top of run12's short messages;
   - (b) a frame-level "no character on noise" loss: on frames more than ~0.3 s from any mark of the copied
     station (the simulator knows), penalise probability of characters (blank and space allowed). For empty
     windows CTC already is −Σ log p(blank), so weighting empty windows up is the same idea;
   - (c) labels without inaudible characters: drop characters whose per-character SNR (privileged, from the
     simulator) is below a threshold near the detection limit ("if you cannot hear it, do not write it"). Costs
     some sensitivity at the threshold and changes what our absolute SNR thresholds mean (the comparison with
     e04 on the same bench stays fair).
4. **Only if call-shaped false strings stay above e04's after 3**: sequence-level minimum-risk fine-tuning (MBR /
   MWER): N-best from a CTC prefix beam search, a cost per hypothesis (edit distance with expensive insertions in
   noise and very expensive invented call/report strings, deletions still charged so silence does not win), loss =
   expected cost under the model's renormalised hypothesis probabilities, mixed with CTC. Slow and fiddly; needs
   the beam search (also needed for the callsign model, docs/DECODING_POLICY.md).

**On "backpropagating through CTC":** training already backpropagates through the CTC loss (the sum over all
alignments). The decoding (argmax / beam, collapse, stitcher) and the task metric are discrete and have no
gradient; minimum-risk training (4) is the way to train toward the metric anyway, and the frame penalty (3b) is the
cheap direct version for the noise case.
