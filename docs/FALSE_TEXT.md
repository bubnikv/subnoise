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
