# Station-change output: design note (proposal, 2026-12-24)

**Goal.** The model tells when one station stops and another starts on the same channel: the CQ station and its
caller, a pile-up's next caller, a QSO's two sides. A skimmer then attributes callsigns to the right station
(fewer busted spots), and the stitcher can break overs where the station changes, not only at long pauses.

## What the model gets

- **A new auxiliary head**, like the key-state head: one logit per output frame (30 ms), "a different station's
  first mark starts here". It is trained with binary cross-entropy against a target smeared ±3 frames (±90 ms,
  a triangle, so the exact frame is not demanded), weight about 0.1 of CTC (tuned like the key head). The CTC
  text is unchanged: no new tokens (memory records an earlier decision against speed/frequency-change tokens in
  the text, and a head keeps the text task clean). On the fused C kernel it costs nothing: another free
  classifier column next to the key head.
- Optionally later: a per-frame station embedding (8 dimensions, contrastive: frames of one station close,
  of two stations apart). More general (also "the first station is back"), harder to score. Not in stage 1.

## Training data: an "exchange" scene

A new scene kind (both simulators, Python reference and csim, same defaults; off unless `--exchange-prob` > 0):

- 2-3 overs in the 12 s window, alternating stations A, B (A again for a third over), separated by a gap drawn
  from real turn-taking: 0.1-1.5 s, skewed short (contest callers jump in fast; CWformer's multi-fist training
  is also short-biased).
- **Per station, drawn independently:** pitch offset, SNR (±0-15 dB apart), channel (fading preset, Rician),
  speed (WPM), fist (KeyerStyle: dah/dit ratio, weighting, jitter, element and character spacing), keying shape
  (rise time; clicks, chirp, drift via TxImpairments).
- **Hard cases on purpose** (as CWformer does): 35 % of pairs with almost the same pitch (< 3 Hz apart), 30 %
  with the same speed within 1 WPM, 30 % with similar fists. Otherwise the head learns "a pause" or "a pitch
  step" instead of a station change.
- **Negatives:** the same station pausing for the same gap lengths between its own overs (no change label), so
  a gap alone is never enough.
- **Text:** real exchange shapes (CQ TEST call call / call / call 5NN 14 / TU / call? / AGN), callsigns drawn
  evenly over the valid call structure.
- **Labels:** the CTC text is the concatenation of every copied over, a space between overs; the key-state
  label covers every copied station; the change label sits at the first mark of each new station.

**The one rule to settle: which second station is copied?** Today a co-channel station 8-40 Hz off and
6-20 dB weaker is QRM: the model must ignore it. In an exchange the other station is copied. A skimmer's
channelizer centres a channel on each line, so a station within about ±10 Hz of the tile centre belongs to
this channel and one farther than about 20 Hz gets its own channel. Proposal: exchange stations within ±10 Hz
(copied), the existing co-channel QRM moved to ≥ 20 Hz (ignored), nothing in between, so the two tasks do not
contradict. This changes the existing "cochannel" impairment's range (8-40 → 20-40 Hz), a separate single change
that should be tested first on its own (one change per run).

## Evaluation

- **Simulated:** a new eval group "exchange" in eval_bench (fixed seeds): change detection (precision and recall
  within ±150 ms, false changes per minute on single-station overs) and CER of the copied text, against the same
  model without the head (does the head cost text accuracy?).
- **Real, spliced:** pairs of reviewed cw-morse1 clips from different recordings (different stations, receivers,
  fists), joined with a 0.1-1.5 s gap of their own noise, rendered at the same tone: real station differences with
  exact labels. Negatives: adjacent clips of the same window and frequency.
- **Real, as labelled:** cw-morse1 sessions with `handoffs_json` (only 13: a sanity check, not a benchmark), and
  later OK1HRA's CQ WW recordings, where the CQ station and callers alternate on each run frequency.

## Plan and cost

1. Exchange scene in the Python simulator + tests; then csim with a parity test (identical labels and keys,
   features within 1e-4).
2. The head and its loss (`--change-head`), exporter column, eval group, spliced real set.
3. Runs (one change each): (a) the co-channel range change alone; (b) exchange scenes + change head.

About a day of work before the first night run. **Risks:** simulated station differences cruder than real ones
(the spliced real set measures that); zero-beat callers at the same speed and fist are ambiguous even for a
human; the head may cost a little CTC accuracy (measured); csim parity work.
