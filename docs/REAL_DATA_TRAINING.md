# Training on real air: reviewed clips, and distillation from CWformer (proposal, 2026-12-24)

So far every model of ours trained on simulated audio only. On real air (cw-morse1 test split) we are ahead of e04
when noise surrounds the signal, behind on tight cuts and false text, and CWformer (~20 M parameters, ~170× our
CPU) is ahead of everyone as cut. Real audio is the lever we have not pulled. Two sources, two stages.

## Stage A: reviewed real clips (cw-morse1 train split) with real key timing

- **Data:** 124,515 accepted train clips (96.8 h, 680k characters), 8 kHz mono, text agreed by several blind
  readers (1,117 also reviewed by a person), per-clip tone, speed and SNR (250 Hz reference), and the **marks
  table: 1.8 M measured key-down intervals** (microsecond start/end, symbol index).
- **Front end:** each clip through decode_wav's path, as at evaluation (tone from the dataset's `tone_hz`, else the
  strongest peak; moved to 800 Hz; 3200 Hz; 11-bin STFT; e04's per-window normalisation). Clips are short (median
  ~6 characters) and tightly cut: pad each into a training window with its own noise (the quietest 20 % of 20 ms
  frames, as eval_offair's padding) or with cw-morse1's noise recordings, at a random position, sometimes cut at
  the edge (that also trains the tight cuts run15_edge targets). Precompute features once (small: 11 bins × frames).
- **Labels:** the clip text (normalised to our 42 characters; prosigns as our training text writes them) for CTC;
  the marks as **key-state targets** for the key head (real key-down timing under fading and noise), with frames
  near ambiguous marks masked out of the key loss (the CODEX survey's advice: exclude ambiguous timing from the
  auxiliary loss, keep the text label).
- **Mixture:** keep the simulator stream (exact labels, every impairment, the false-text fixes) and mix in real
  windows, e.g. 25 % real at first. Fine-tune from our best checkpoint (run8 or the next base), not from scratch.
- **Splits:** verdicts on the **test split** only (3 recordings, disjoint). The validation split shares two
  recordings with train (14040 kHz 2026-12-06 and 7040 kHz 2026-12-07, a one-minute guard): usable for checkpoint
  selection with that caveat, not for verdicts. Never train on test or validation audio.
- **Risks:** label noise (machine-agreement labels; audit a stratified sample), one contributor's receivers and
  antenna (US, 20/40 m) dominate, so the gain on other stations is uncertain (OK1HRA's data is the out-of-domain
  check); overfitting to tight crops; the 250 Hz vs 500 Hz SNR reference when comparing with the bench.
- **Cost:** a loader for precomputed real features next to csim's stream in train.py; one run (~3 h).

## Stage B: distillation from CWformer (the user's proposal)

**What it buys.** The reviewed clips are what cw-morse1's readers agreed on: short, mostly clean excerpts. The
dataset also has **2.0 M receiver-window recipes** (40 s channel windows on the 59 masters, mostly untranscribed:
every candidate signal, weak and overlapping ones included) and we will have OK1HRA's CQ WW recordings. CWformer
can label that unlabelled audio, giving many hours of real air with text: more stations, fists, fading and
receivers than the reviewed clips.

**Sequence-level, not frame-level.**
- Frame-level distillation (matching the teacher's per-frame posteriors) does not fit: different vocabularies
  (65 classes incl. prosign tokens vs our 42), frame rates (20 ms vs 30 ms), and above all different timing:
  CWformer is causal and trained to hold back prefix-ambiguous characters until the letter gap, so its CTC spikes
  come later than ours. Forcing our window model onto its spike timing would teach the wrong alignment.
- **Sequence-level distillation:** the teacher's text (greedy, or beam N-best) becomes the CTC label of the
  student's window. No alignment, robust to the timing difference, and the student keeps its own spike timing.
- The vocabulary maps cleanly: prosign tokens to our training text's prosign spelling, characters outside our 42
  dropped (and the window dropped if that changes meaning).

**Same input for teacher and student.** CWformer copies one station from receiver audio and picks the signal
itself; our model decodes one channel. Render each window as cw-morse1 renders its clips (complex shift, receiver
filter ±225 Hz around the candidate, tone 700 Hz, 8 kHz) and give both the same audio, so the teacher hears the
student's station and little else. The filter is required, not optional: CWformer fails on noise filling an open
band (it copies a bench over at 0 dB through 450 Hz, not even at +6 dB without; FALSE_TEXT.md).

**Teacher quality on unseen audio.** On the simulator's bench (EXTERNAL_DECODERS.md) CWformer is ~2.4 dB behind
e04 and ~2.9 dB behind run8 in AWGN, and fails in fast fading where run8 copies at ~+5 dB. Its cw-morse1 lead may
partly come from having been developed on those references. So: teacher labels only for confident, agreed
windows; never as the only source for weak or fading signals; validate the teacher on OK1HRA's data first.

**Teacher errors, and how to keep them out.**
- CWformer's CER on real air is 4-9 %; its errors are mostly **deletions on weak signals and in long noise**, and
  it is below us under 10 dB SNR. Its labels would cap our weak-signal sensitivity at its level if used blindly.
- Filters: keep a window only if (i) the teacher's per-character posterior is confident, and (ii) an independent
  decoder agrees (e04 and/or our current model; edit distance below a threshold), or the dataset's own reading
  exists and agrees. Weight by agreement rather than hard thresholds where possible.
- **Coverage bias** (SparkGap's warning): agreement filters favour strong, easy signals. Measure the SNR, speed
  and fading distribution of the accepted windows against the pool, and keep weak windows where several decoders
  agree. The simulator stays in the mix for everything below that.
- No label from the teacher where our simulator already knows the truth: on simulated audio the true text plus
  the privileged per-character SNR (FALSE_TEXT.md plan 3c) is better than any teacher.
- Contamination: CWformer was developed on cw-morse1's references. That does not leak into the student as long as
  we never distil on test or validation audio. Whether CWformer's lead on the test split is partly contamination is
  being checked with its synthetic-only predecessor CW-Former v1 (EXTERNAL_DECODERS.md).

**Cost.** CWformer int8 runs at about 0.07-0.1 real-time factor per thread: one core labels ~10-14 h of audio
per hour. 1,000 h of windows ≈ 70-100 core-hours (a night on 8 cores, competing with csim during training, so
better in a gap between queues). Labels are computed once and stored with their confidences. The 2.0 M recipes
total far more audio than that (overlapping channel windows); sample them stratified by recording, band and SNR.

**What the student can and cannot inherit.** It learns from more real audio, not the teacher's architecture: a
0.2-0.8 M window model will not reach a 20 M causal model everywhere. Expect the gain mainly on real-air effects
(fists, receivers, noise, tight cuts); keep e04-comparable deployment (d64 kernel) as one target and d128 as the
other.

## The annotated real data is skewed toward readable signals (2026-12-25)

- cw-morse1 labels exist only where several blind readers agreed: reviewed train clips have median SNR 9.3 dB in
  250 Hz (test 12.2 dB), 2.7 % at or below 0 dB. CWformer's own audit of its real training clips: median 17.8 dB,
  1.4 % at or below 5 dB, 0.7 % with > 10 dB fading within a clip.
- The band during CQ WW CW 2026 (RBN, ~8 M CW spots a day): 23-26 % of spots at or below 10 dB, 7-9 % at or below
  5 dB; **20-23 % of stations never heard better than 10 dB by any skimmer worldwide**, 6-8 % never better than
  5 dB (censored: undecodable signals are never spotted; RBN's SNR scale differs from the 250/500 Hz references).
- Consistent with the decoders: CWformer (real-trained) wins on strong real signals, run8 (simulator-trained) on
  weak real ones, and CWformer collapses on simulated weak/fading signals. A decoder trained mostly on the nice
  real data is fragile exactly where rare DX happens. Hence: simulator as the backbone, real data as a minority
  for realism, no regression on the synthetic bench allowed, and real clips pushed into the weak/fading regime.
- **Real clips under simulated channels** (`scripts/eval_faded_real.py`): the signal is separated from a strong
  clip with its measured marks (tone shifted to baseband, ±60 Hz, mark-gated), passed through our Watterson channel
  simulator, recombined with the clip's residual, and noise shaped like the clip's own is added to a target SNR.
  Real fists and receivers, controlled fading and SNR, trusted labels. Evaluation first (`runs/faded/v1`), then a
  training augmentation (Stage A3).

## Order and runs (one change each; verdict on the test split, false text, callsigns, and the bench)

1. Stage A1: real reviewed clips (text only) mixed 25 % into the simulator stream, fine-tuned from the base.
2. Stage A2: + marks as key-state targets.
3. Stage B1: + CWformer-labelled cw-morse1 windows (filtered, stratified), first a few hundred hours.
4. Later: OK1HRA CQ WW windows labelled by CWformer and cross-checked with CW Skimmer and RBN (the alignment plan).

The false-text runs (FALSE_TEXT.md) and run15_edge are independent of this and can go first or interleave; the
next base model after tonight's reports is the starting checkpoint.
