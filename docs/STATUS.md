# Status and next steps (2026-12-27 morning)

Goal (user): improve decoding as much as possible while staying comparable to DeepCW v2 narrow (e04). Three target
models (docs/EVALUATION_AND_ROADMAP.md): **M1** IonoSpotter model (e04's CPU or less, better, stream-ready
posteriors), **M2** DX / contest operator assist, **M3** annotation model (self- / spot-supervised). The full
record of 2026-12-25 is docs/SESSION_2026-12-25.md. Direction since 26 Dec: docs/TEACHER_PLAN.md (broad synthetic
data, a large full-context teacher, distillation on unlabeled real air; call labels and station lists parked).

**1 Jan 2027 (newest; pre-registrations in runs/offair and runs/skimmer *_preregistered.txt, local).**
- **Log referee for contests** (scripts/logref_score.py): a station counts as running where >= 3 CQ WW loggers logged
  it within +-0.5 kHz of their median in +-120 s, and our detector saw a line within 0.15 kHz. 21 contest slices,
  4,324 runners: RC1 65.1 %, e04 63.8 % (only RC1 110 / only e04 56, p = 3e-5), CW Skimmer 23.9 % (its 10-minute
  re-spot interval understates it). The CW Skimmer referee confirms only what it read itself: there both tie.
- **mr96** (rc1t1 recipe): validation 3.03 / 3.24 vs d96 3.52 / 3.63, test 2.07 / 2.19 vs 2.25 / 2.45, bench +0.5 dB,
  int8 +0.00; contest replay level with d96 so far (13 slices: 20 / 12, p = 0.22). Retrained on RC1's recipe
  (q7_mr96_rc1, 2 seeds). d128 rejected (validation -0.12 against the -0.3 bar). mr128, mr5: evals pending.
- **Spot policies:** tiered dictionaries (P1: unknown calls need 3 reads) cut contest false + bust spots 37-43 % at
  -0.1 recall but only 3-6 % off-contest: fails its bar, confirmation on fresh slices (s5) running. Role evidence RHK
  (CQ / DE evidence plus known call) adopted off-contest: bad spots 447 -> 140 / h at recall 42.3 %.
- **Weak stations:** off-contest RC1 ahead at referee SNR 10-20 dB (18 / 1, p 8e-5); contest tie per SNR bin.
- **Grammar beam in libdcwt** (docs/GRAMMAR_BEAM.md, tests/test_grammar_beam.py): token-passing beam over word
  classes with dictionary and track-memory priors; boundary-only (changes spaces, never letters); width 1 = greedy
  exactly. Synthetic tuning: changes 10-20 % of transmissions (torn calls joined, glued words split), found and false
  spots identical to greedy. Off-air CER (M2 text): worse, validation +0.47, test +0.55 points (letters identical):
  NONWORD is scored per word, so the beam joins fragments the sender spaced ("N G" -> "NG"); needs a fix round.
- **Off-contest referee cleaned by RBN consensus** (scripts/rbn_clean.py, --clean 2): 1238 -> 1062 referee calls,
  the removed ones read by no decoder; rc1 timed recall 42.4 -> 49.3 %, e04 40.2 -> 46.8 %; no verdict flips.
- **Temperature for Dan's extractor** (scripts/calib_temp.py): RC1 T = 1.6, mr96 T = 1.8 bring err@0.9 to e04's
  level while more characters stay above 0.9 (68-76 % vs e04 59 %).
- **e04 int8:** exact emulation q8 / q8a / q8m +0.11-0.13 / +0.08 (validation), +0.13 / +0.10 (test): q8m fails the
  +0.10 bar by 0.002; the C kernel (AVX-VNNI) reproduces it (7.0 -> 7.1 % test) at 1.16x speed on an E-core.
  Round C (asymmetric activations, SmoothQuant folded into the LayerNorms, a per-group scan) queued.
- **Licence:** engine/kernel/stream (the streaming kernel, bindings, .dcws weights) MIT; SDRIAK's dcwn stays GPL.

**31 Dec 2026 (pre-registrations and verdicts in runs/offair/*_preregistered.txt, local).**
- **Release candidate: RC1** (q7_m1b_rc1, online KD from teacher v2). rc1t1 (teacher v1 + --kd-skip-special + EMA)
  passed bench and clips but failed the contest replay: only rc1t1 24 vs only RC1 61 calls (p = 7e-5).
- **Lead: mr96** (d96, 4 layers at rates 1,2,2,1; cost = d96, int8 exact). Seed 1, one-pass release, validation
  3.03 % vs d96 (same recipe) 3.52 / 3.63 % (both "worse", 101 / 107 clips against 49 / 45); test level (1.50 vs
  1.54); int8 + int8 attention +0.03. Gain sits at 0-10 dB SNR and short clips (scripts/clip_diff.py,
  runs/offair/mr96_clipdiff_*.txt). Seed 2 and the remaining criteria (bench, contest replay, cost) pending.
  mr96 / d128 were trained on the rc1t1 recipe: compared against d96 rc1t1 seeds; the winner is retrained on RC1's.
- **Replay call finding.** The detector loses ~0 % of CW Skimmer's contest calls (98.4 % within 150 Hz); the cap is
  read counting: a runner's run is one detected transmission. **Timed counting adopted** (scripts/policy_timed.py:
  reads dated by their character offset): contest recall e04 51 -> 84 %, rc1 52 -> 85 %, false / h +31 / +39 %;
  off-contest (o1m + o2, 22 slices, RBN truth) rc1 27 -> 42 %, rc1 vs e04 36 vs 9 (p = 7e-5). Per band (contest) rc1
  and e04 are level on 160-15 m.
- **Synthetic band with known truth** (scripts/synth_band.py; 40 stations / 5 min, S1 20 m-like, S2 --lowband with
  raw QRN crashes, crackle, close neighbours; /mnt/data/subnoise/derived/synthband). SNR500 at 50 % found: S1 e04
  -4.1 / rc1 -4.3 dB; S2 e04 -2.5 / rc1 -3.7 dB (19 vs 0, p = 4e-6). Our lead is in harsh conditions.
  Detector v2 (1 s cell means, frames median-normalised; --detector v2:2) +0.3-0.4 dB only: not adopted. Its noise
  estimate is the bin's 20th percentile, so a weak line keyed > ~50 % of a slice raises its own floor.
- **Repeat combining at the CTC posterior level: no gain** (scripts/combine.py, combine_preregistered.txt): peaky
  posteriors give a repeat that is not read exactly P(contains call) ~ e^-10..-30; as a supplement to timed +0 / +1
  stations. Contains-scoring must be word-bounded (' c '), or fragments outscore their call.
- **Impulse front end (user):** a wideband impulse suppressor (SDRIAK ImpulseRepair) will run before the decoder,
  maybe with a repaired-sample mask input; IonoSpotter has no blanker in its CW chain. Parked until the user says go.
- Tests: tests/test_replay_policy.py (spots_of, timed reads, policy and rivals, detector v2, combiner scoring).
- Pending data: o2b / o2d (40 m held-out nights) download; no off-contest 80 / 160 m exists on the server.

**Caveat and per-recording check (27 Dec):** the evidence rests on few large recordings: test = kc2lrc (3,640
clips), HDSDR 14046 kHz (1,855), forty.wav (61); the independent validation set is 91 % one recording (HDSDR
7040 kHz, 1,741 of 1,915 clips) plus short websdr snippets. Padded, label-tuned, change against q7_m1b in points
(letters only in brackets):

| recording | q7_m1b | seed 2 | kd256 | mr | broad | t256s |
|---|---|---|---|---|---|---|
| kc2lrc (test) | 1.89 % | −0.09 (−0.10) | **−0.14 (−0.23)** | −0.09 (−0.08) | −0.07 (−0.01) | −0.33 (−0.25) |
| HDSDR 14046 kHz (test) | 5.55 % | +0.02 (−0.09) | **−0.24 (−0.33)** | −0.03 (−0.02) | +0.22 (+0.02) | −0.78 (−0.74) |
| HDSDR 7040 kHz (validation) | 4.21 % | −0.18 (−0.25) | **−0.46 (−0.48)** | −0.38 (−0.25) | +0.43 (+0.51) | −0.96 (−0.73) |

kd256 beats q7_m1b on each large recording, each time by more than seed 2 does; broad text is neutral on
kc2lrc and worse on both HDSDR recordings. More independent real recordings would make every verdict firmer.

**Spacing vs letters (27 Dec):** after label tuning, word spaces are 44-56 % of the remaining padded errors (deleted
spaces 5x inserted). Many are the references following the sender's timing inside words and calls ("W7 G KF",
"A L S O", "5 6 9 E M 2 6") where the model writes the word ("W7GKF"): partly the reference's convention, so
letters-only CER (`offair_compare.py --no-spaces`) is the second decision metric. Padded, label-tuned, letters only,
paired against q7_m1b (test 1.68 %, validation 2.93 %):

| | test | validation |
|---|---|---|
| q7_m1b_s2 (seed 2) | −0.10 [−0.20, +0.00] | −0.09 [−0.36, +0.16] |
| q7_m1b_kd256 | **−0.25** [−0.36, −0.16] | **−0.42** [−0.66, −0.18] |
| q7_m1b_mr | −0.05 [−0.17, +0.06] | −0.19 [−0.43, +0.07] |
| q7_m1b_broad | +0.01 [−0.10, +0.11] | **+0.46** [+0.21, +0.71] |
| q7_t256s (teacher) | −0.39 [−0.51, −0.27] | −0.60 [−0.90, −0.31] |
| e04 | +1.74 [+1.45, +2.06] | +3.21 [+2.54, +3.90] |

**Unlabeled real air (q7_m1b_unl: KD on 167k unlabeled OK1HRA windows, q7_t256s's stored top-8 posteriors, 25 % of
each batch):** test padded −0.06 (letters only −0.13 [−0.24, −0.04]), cut −0.99 [−1.25, −0.74]; validation padded
−0.20 [−0.52, +0.08] (letters −0.26 [−0.54, +0.00]), cut −1.01 [−1.43, −0.63]; bench −1.37 dB (q7_m1b −1.14); false
characters on noise recordings 18 vs 47 per hour; calls padded 97.0 %. About half of online KD's padded gain, at full
training speed (1,000 vs 550 samples/s). Queued: q7_m1b_kd256_unl (online KD + the unlabeled rows) in place of
KD seed 2.

**Pseudo labels (q7_m1b_unlp: CTC on q7_t256s's greedy transcripts of the unlabeled windows, gate 0.8, 32 % kept):**
test padded −0.05 (letters −0.06), within noise; cut +0.81 [+0.58, +1.05] worse (truncated characters at the
windows' edges become hard targets; frame-level KL keeps the teacher's uncertainty there); bench −1.20 dB. KL to
the posteriors (q7_m1b_unl) is the form to use.

**Noise beds (q7_m1b_bed, OK1HRA band noise under 0.5 of scenes):** decoding neutral everywhere (test padded −0.04,
validation padded −0.06, letters only within ±0.1, per recording −0.03 / −0.05 / 0.00; cut −0.48 on test, +0.21 on
validation: seed-level noise), calls padded 97.1 vs 96.2 %, bench −1.24 vs −1.14 dB, and false characters on
cw-morse1's own receiver-noise recordings (independent of OK1HRA) 9 vs 47 per hour (0.56 h, small sample, large
effect). Recommended for the full teacher run and the next students (the screen stays architecture-only).

**Broad text (q7_m1b_broad, 0.5 of scenes):** test split neutral on padded (+0.02), better on cut clips (−1.10
[−1.43, −0.76]), calls padded 96.8 vs 96.2 %, bench −1.24 vs −1.14 dB, fewer false exchange tokens on noise; but on
the independent validation recordings padded CER is worse (4.69 vs 4.34 %, +0.35 [+0.02, +0.68]) and cut is
within noise. Not adopted for the teacher screen (architecture only against q7_t256s).

**Edge characters (27 Dec evening; scripts/edge_tests/, synthetic Morse with exact element timing, 20 and 6 dB):**
e04 and CWformer decode whatever touches the audio edge: intact characters 99-100 %, but a truncated character
comes out as its visible remainder in ~98 % (a cut "I" reads "E": busted calls). Our streaming models drop
anything at the edge (intact 1-11 %, truncated 0-2 % remainders); they switch at about one dit (intact 95-100 %
with 50-100 ms of noise before / after the mark), every decoder is at 100 % beyond a character space.
**Agreed rule (user):** a first / last character is decoded only when at least a character space (~3 dits, with
jitter tolerance) of noise separates it from the stream edge; closer ones are not decoded and their word is
flagged incomplete. Enforced by a decoder guard (stream text decoder: character frames + key-down, dit length
from the stream's own marks), not by the model. IonoSpotter: pre-roll >= 1 s (2-3 s preferred) from a look-ahead
buffer before the detector, flush only after the hangover. Consequence: the cw-morse1 "as cut" score (median
52 ms of noise before the first mark) is not a target; padded clips and the edge sweep under the rule are.
q7_m1b_edge (labels 0-30 ms from the edge) commented out: it would teach the opposite.

**Contest replay of trunc_join (29 Dec 16:00; runs/skimmer/s3_report_points.txt, rules pre-registered in
runs/skimmer/s3_preregistered.txt): LEVEL.** tj_1p (one-pass C kernel) vs m1b_1p, current policy, all 8 slices: Skimmer
calls found by only one 25 vs 21 (p = 0.66), false spots 478 vs 441/h (+9 %). Report slices, current: recall 245 vs
246/454, false 468 vs 465/h; recall point 380 vs 372/454 at 972 vs 1023/h. All four replayed models (e04, run16_real,
m1b_1p, tj_1p) sit within 507-524/958 at the current policy, while the policy spans 51-84 % recall on any one model.
So clip CER differences of ~0.5 point do not reach the skimmer's spots; the replay (`replay_merge_score.py --new X
--sign X m1b_1p`) becomes a standard evaluation for M1 candidates, and M1 effort moves to the spot policy. The blind
set is small (0.67 h, 46 discordant calls): it detects only large changes; more slices would sharpen it.

**Seed spread is the largest effect we measure (30 Dec afternoon).** Test pad 1 label prosigns: trunc_join s1 3.05 /
s2 3.90 %, RC1 s1 4.37 / s2 3.19 % (RC1 s2 vs trunc_join s1 +0.13, n.s.). The bad seeds train as well as the good ones
(final CTC loss 0.659 vs 0.675, training-distribution CER 25.3 vs 25.5 %); they fall behind on the quick bench by
20-40k steps and stay ~2 points worse (best.pt at 102k / 92k). So the training data does not pin down behaviour in
the conditions we test (slow speed and slow fading at good SNR, real air), and the seed decides it. Consequences:
single-seed A/B results are not reliable below ~1 point (bootstrap intervals cover clip sampling only); "RC1 worse"
was seed 1. Two-seed oracle (better text per clip): test 2.44 % vs 3.05 / 3.90 (errors in both 564 clips, only s1
135, only s2 361): partly systematic, partly complementary. Frame-level averaging of two seeds fails (36 % CER): CTC
spikes sit on different frames per seed. Queued (runs/offair/seedvar_preregistered.txt): trunc_join s3, prosigns
without the join head (tj_nojoin s1 / s2), trunc-only s2; the last three with --ema 0.9998 (train.py: averaged
weights saved as ema.pt, training unchanged).

**10 WPM floor = word spacing.** At 10 WPM and high SNR every model has a flat error floor (q7_m1b 6.9 %, trunc_join
8.6, s2 12.7, RC1 s1 13.8 / s2 8.5, t256s 5.7, e04 6.0 %), nearly all spaces inserted / deleted / swapped (speed pilot:
307 of 310 errors), letters right. The floor tracks seed quality, and splits / glues calls (the contest replay's
"glued" misses).

**Speed pilot (q7_m1b_tj_fast, --fast-prob 0.4) fails its pre-registered guard.** Bench speed rows 10-15 WPM: 10 WPM
never reaches 10 % CER (floor 15.2 % vs 8.6 %; spaces), 12 / 15 WPM +0.3 / +0.2 dB; 18-45 WPM 0.1-0.3 dB better; all
groups -0.12 dB vs trunc_join. Not adoptable as is (guard), whatever the replay says; its replay runs for information.

**One-pass gate and the C live decoder (30 Dec).** The word gate in one-pass costs nothing on clips (test +0.01 n.s., 3
clips; validation 0). Bias + gate package passes the clip stage on both seeds (test -0.17 / -0.26, validation -0.19 /
-0.27); contest replay running (tjb). eval_offair now decodes one-pass in C (@kernel,onepass): equals PyTorch on all
1915 validation clips, 70 s per model; with int8 matrices + int8 attention and the package 3.59 % = float 3.59 %.

**Teacher v1 (t256s) as the next teacher.** Contest replay, 2 slices (282 calls): mean exact readings t1 1.91, e04
1.84, tj_1p 1.85, m1b_1p 1.83; t1 more than m1b_1p on 31 / 13 calls (p 0.01), vs e04 32 / 20 (n.s.). Bench vs
trunc_join: better in every group, fading_speed -2.46 dB, fading -1.49, 10 WPM floor 5.7 %. Its targets contradict
our prosign / cut labels, so train.py --kd-skip-special skips online distillation on those simulated rows (~45 % of
simulated rows; real rows always distilled).

**RC1 contest replay:** better than q7_m1b on both pre-registered sets (8 slices 25 / 12 calls, p 0.047; 13 slices 31 /
15, p 0.026; false spots -3 %).

**31 Dec morning: the seed spread comes with the truncation rule (slow-speed floor), not capacity, int8 or overfitting.**
- Quick bench "12 WPM @+10 dB" (mean of the last 5 evals): 16 runs without --trunc-prob 1.4-4.0 % (q7_m1b s1 / s2
  2.8 / 1.6); 16 runs with it 2.0-13.2 % (trunc s1 / s2 2.4 / 12.2, trunc_join s1 / s2 / s3 3.9 / 11.5 / 10.3, RC1
  s1 / s2 13.2 / 4.7), teacher v2 (d256, trunc) 18.9 %. Bad seeds jump at 40-70k steps and stay. Training-distribution
  CER is the same for all (24.6-25.3 %, loss 0.69-0.73, lr decayed to 2e-5): the seeds fit the training data alike and
  differ where its labels are ambiguous (trunc rule: characters with < 2 dits of silence to the window edge unlabelled,
  a speed-relative rule the net must infer at slow speed) -- underspecification; a 4x wider net has it too.
- Diagnostic (40 overs, 12 WPM, +10 dB): **windowed** trunc s1 / s2 3.09 / 9.47 %, RC1 s2 / s1 3.85 / 11.41 %: the bad
  seeds delete characters and turn them into spaces ("93YKST" -> "3YKST", "D6QLY" -> "D QLY") where windows join;
  **one-pass** 1.52 / 1.90 / 1.69 / 1.52 %, the same errors for all (split letters inside words, the word-gap rule at
  12 WPM). The slow-speed spread is windowed decoding × the truncation rule (a 12 WPM character outlasts the margin a
  3 s window can give it), not the live decoder. The quick bench (best.pt choice) is windowed. Seed screening on this
  item withdrawn before it acted.
- int8 (W8A8 + int8 attention, one-pass C, release) vs float on 6 seeds: test -0.03..+0.02 all n.s.; validation level
  on 5, trunc_s2 +0.09 (13 clips). Seed-to-seed differences move ~180 of 1915 validation clips; int8 moves 8-14.

**31 Dec night: seed spread is the base recipe's; one-pass shrinks it; rc1t1 s1 leads; o1 level.**
- Base recipe seed 2 (q7_m1b_trunc_s2, no prosign audio, no join head), windowed: test 3.63 % vs s1 2.89 (+0.74),
  validation 5.26 vs 4.24 (+1.02), fading_speed +3.84 dB vs q7_m1b (s1 +0.06). Seed-spread item 4: neither the prosign
  audio nor the join head; the recipe itself spreads this much between seeds.
- One-pass C clips (runs/offair/opseeds_*; plain / release): trunc s1 2.49 / 2.34 test, 3.56 / 3.41 val; s2 2.77 / 2.48,
  4.00 / 3.69. The s1-s2 gap is 0.28 / 0.14 (test) and 0.44 / 0.28 (val) against 0.74 / 1.02 windowed: about 2-3x
  smaller in the live decoder. Release decode better on every model by 0.1-0.3.
- rc1t1 s1 (teacher v1): one-pass release test 2.25 %, val 3.52 % (RC1 s1 2.43 / 3.83, RC1 s2 2.27 / 3.57; q7_m1b
  3.09 / 5.84). Windowed bench fading_speed +0.86 dB vs RC1 +2.86; ALL +0.03 vs +0.35. Verdict needs s2 (~10:30); s3
  queued after it for release selection (the pass test stays two-seed as written).
- EMA (ema.pt vs best.pt, windowed): test -0.16 / -0.05 / +0.12 (trunc_s2 worse), validation n.s. ×3. Weight
  averaging (best+last, best+ema+last; one-pass release) NOT adopted (runs/offair/wavg_result.txt): significant on
  validation in 1 of 7 runs; it helps weaker seeds (RC1 s1 test -0.14, val -0.20) and not the good ones.
- Off-contest o1 (17 Oct 20 m, 5 × 300 s, RBN truth; runs/skimmer/oct17_preregistered.txt): every pair LEVEL on found
  calls (rc1 vs e04 10 / 5, p 0.30). Exact readings per RBN call: rc1 1.15, e04 1.09 (24 / 10 calls, p 0.024). rc1 has
  +29-35 % more unconfirmed spots than m1b_1p / tj_1p (+15 % vs e04), almost all in the 08:47 slice (contest traffic):
  13 of 18 rc1-only are known calls the other models read once, many apparently callers answering a CQ (RBN spots only
  CQing stations). Listening audit pending (scripts/audit_prepare.py, 50 items, local page).
- Speed pilot replay (information only; it failed its bench guard): 74 / 21 calls vs tj_1p (p 4e-8), false -10 %.

**30 Dec evening: join head not the cause; seed spread mostly windowed; 0.7 s word-gap rule; release decode.**
- Join ablation (runs/offair/seedvar_preregistered.txt): prosign audio without the join head, two seeds: test 4.09 /
  3.33 %, validation 5.40 / 4.61 %, fading_speed +1.38 / +1.38 dB vs q7_m1b. The pre-registered "join supported" needs
  both within 0.3 points of each other and within +1.0 dB: **fails on both counts**. trunc_join s3: test 3.81 %,
  validation 4.75 % (s1 3.05 / 4.44, s2 3.90 / 5.71), fading_speed +2.68 dB. Five seeds of two recipes span 3.05-4.09 %
  on test: the recipe's seed range is ~1 point (windowed decode). trunc s2 (no prosign audio) is the last arm.
- **The spread is mostly a windowed-decoding effect.** One-pass C (the live decoder), test s1 / s2: 2.69 / 2.79 %
  (windowed 3.05 / 3.90); validation 3.78 / 4.43 (4.44 / 5.71). One-pass synthetic bench (runs/eval/*_op.txt, vs
  q7_m1b one-pass), fading_speed: trunc_join s1 -0.08, s2 +0.82, s3 -0.32, RC1 -0.06 dB (windowed: +0.84 / +2.96 /
  +2.68 / +2.86); all three groups: +0.00 / +0.60 / -0.21 / -0.13. The slow-fading regression is a windowed-decoding
  artefact (window edges); in the live decoder only seed 2 stays worse, by less.
- Checkpoint selection is not the cause: last.pt (150k) vs best.pt (quick bench), test: trunc_join s2 +1.08, RC1 s1
  +0.21, RC1 s2 +0.15 (all worse); validation +0.48 / +0.21 n.s. / +0.02. EMA (tj_nojoin s1): ema.pt test 3.94 vs
  best.pt 4.09 (-0.16, significant), validation 5.35 vs 5.40 n.s. Late training drifts away from real air; averaging helps.
- **Word-gap rule (decode).** The 10 WPM floor is mostly the stitcher's 2.01 s blank rule (a slow digit plus its gap
  trips it) and the 1.2 s silence threshold above the 10 WPM word gap (0.84 s). Silence rule at 0.7 s, 10 WPM +20 dB:
  t256s 5.66 -> 0.00 %, q7_m1b 6.92 -> 1.32, trunc_join 8.56 -> 2.52, s2 12.8 -> 6.2 (the rest: real lost letters).
  Whole bench (trunc_join): fading_speed -1.08 dB, speed -0.21, text_speed -0.20, others +-0.02. Real clips (one-pass
  C, four models, test and validation): -0.03..-0.05 alone, never worse; with bias + gate RC1 test 2.43 %.
  silence_s default 0.7; StitchCfg.RELEASE = silence 0.7 + bias -0.5 / -1 + word gate 0.5, ctx 3 (eval option
  @release; libdcwt header documents it). The comparison default stays the blank rule (registry yardstick).
- Bias + gate contest stage **passes**: 21 slices vs tj_1p 27 / 10 calls (p 0.008), false spots -5 %.
- RC1 contest replay, 21 slices: vs q7_m1b 56 / 27 (p 0.002), vs trunc_join 65 / 27 (p 1e-4), false spots -3 / -10 %;
  exact readings per CW Skimmer call 1.85 = e04 1.84 (193 / 175 calls, n.s.), busted 0.67 vs e04 0.65.
- Queued (GPU, after trunc s2): q7_m1b_rc1t1 s1 / s2 = RC1 with teacher v1 + --kd-skip-special + EMA (pass bar
  runs/offair/rc1t1_preregistered.txt). Off-contest o1 replay (pre-registered, 17 Oct 20 m, 5 x 300 s; RBN archive
  references, ok1hra_spots.slice_references) runs on the CPU tonight. Note: by RBN density 17-18 Oct is a busy CW
  weekend (EU spots per 30 min 13-16k on Sunday morning vs ~2k on Thursday 15 Oct), so o1 may not be "ordinary
  traffic"; 15 Oct 20 m is in the KD pool ok1hra_unl_r, so it is not a clean alternative.

**RC1 (q7_m1b_rc1, online KD from teacher v2) on clips (30 Dec 09:10): worse.** Test pad 1 label prosigns 4.37 % vs
trunc_join s1 3.05 (+1.32 [+1.12, +1.54]) and s2 3.90 (+0.48 [+0.27, +0.68]); validation 5.84 vs 4.44 / 5.71 (+1.40;
vs s2 +0.13 n.s.); synthetic bench -0.83 dB (slow-fading +2.86 dB). Consistent with teacher v2's blank over-confidence
inherited through KD: RC1 is not a release candidate; a KD student needs teacher v1 or a fixed v2.

**int8 accuracy at d128 (30 Dec; runs/offair/int8_d128, independent validation, pad 1, label-tuned, prosigns):**
W8A8 (weights per channel, activations per frame) vs fp32: q7_t128s (d128 streaming) -0.03 [-0.11, +0.06], run16_real
(d128 window) -0.01 [-0.06, +0.05], trunc_join (d96) +0.03 [-0.02, +0.09]: int8 is free at d128 too. (Both d128
checkpoints are older recipes, 11.3 / 6.8 % vs trunc_join 4.4 %: no capacity verdict from them.) Next: int8 attention
products (quant.attn_int8, ModelConfig.fake_quant_attn, quant_ckpt --attn-bits; int8 key / value caches with per-vector
scales, probabilities u8 per row): runs/int8_attn.sh, windowed and one-pass.

**30 Dec morning setup.** Queued after RC1 seed 2: q7_m1b_tj_fast (trunc_join + --fast-prob 0.4, single change;
decision runs/skimmer/fast_preregistered.txt: exact call readings vs tj_1p on 21 slices, CER / slow-speed guards).
Replay transmission cache (skimmer_replay.py --cache, /mnt/data/subnoise/derived/replay_cache; identical decodes,
~5x faster). runs/replay_waits.sh: teacher v1 on 4 report slices (GPU, after rc1_s2), trunc_join + bias + gate on 21
(after the RC1 seed 2 replay), then tj_fast. Off-contest set o1 pre-registered (runs/skimmer/oct17_preregistered.txt:
17 Oct, 20/30/40 m, 15 mechanical slices, RBN referee + audit) -- needs the download and RBN-only references in the
replay. runs/pool_watch_n28.sh: 67 more CQ WW 28 Nov pieces into the distillation pool (teacher v1 posteriors).
eval_bench --space-bias / --blank-bias.

**Exact call readings on the contest replay (30 Dec; scripts/replay_reads.py, IonoSpotter's spot driver: an
out-of-dictionary call needs >= 3 exact readings).** 21 blind slices, 2,397 CW Skimmer calls, one-pass C decoders vs
e04 (windowed): mean exact readings per call e04 1.84, tj_1p 1.80, m1b_1p 1.81; busted (one-edit) readings 0.65 /
0.79 / 0.73. Paired: e04 has more exact readings on 254 calls, tj_1p on 170 (p 5e-5); >= 3 readings only e04 72 vs
only tj_1p 45 (p 0.016); m1b_1p the same. The deficit sits at strong (CW Skimmer SNR >= 30 dB: 86 / 48, p 0.001) and
fast (28-37 WPM) signals, not weak ones. Where e04 reads the call exactly and tj_1p does not: absent / other 161,
one edit 126, glued to a neighbour (missing word space: "TESTHA7NK", "TUK9AA") 57, split 5. So on contest audio our
models are slightly WORSE than e04 at exact calls despite 55 % lower clip CER: the clip sets do not represent fast
strong contest keying. Unknown-list calls (308): same direction (42 / 23, p 0.025).

**Synthetic weak-signal regression = blank over-confidence in slow fading (30 Dec 07:00; scripts/bench_groups.py,
scripts/slowfade_errs.py).** Bench mean 10 % threshold vs e04: q7_m1b -1.14, pad6 -1.25, trunc -1.36, trunc_join
-1.08, trunc_join s2 -0.38, RC1 -0.83 dB; teachers t256s -2.14, t256v2 -1.44. Paired per group against q7_m1b the
loss sits in one group: fading_speed (flat 1 / 3 Hz and ITU poor at 12 WPM): trunc +0.06, trunc_join +0.84, s2
+2.96, RC1 +2.86; t256v2 vs t256s +6.52 dB (other groups within +-0.6). Every regressing model has --prosign-prob /
--aux-join on top of trimming (q7_m1b_trunc without them is fine). At the top SNR (10 overs x 3 conditions) payload
CER q7_m1b_trunc 1.5, trunc_join 2.8, s2 5.1, RC1 5.6, t256v2 9.3, t256s 1.3 %: whole characters dropped or replaced
by a space inside a fade ("Y8EWJ" -> "Y EWJ", "W6P" -> "W P") -- the same interior deletions as trunc_join s2 on real
clips. Decode bias (space -0.5 / blank -2 + gate) repairs most: s2 2.0, RC1 2.3, t256v2 2.9, trunc_join 1.5,
q7_m1b 1.2 %. RC1 inherits it from teacher v2 through KD.

**Decode-time calibration (29-30 Dec; runs/offair/bias_preregistered.txt).** Two decoder offsets added to the CTC
scores before greedy reading: StitchCfg space_bias / blank_bias (eval options `spb=` / `blb=`; 0 = unchanged decode,
5556/5556 test clips identical; the C-kernel one-pass path applies them too, = PyTorch one-pass on 150/150 clips).
Picked on validation by the two-seed mean, confirmed on test, trunc_join seeds 1 / 2, `--prosigns`, pad 1:
- windowed stitcher, space -0.5 / blank -2 + word gate (wgate=0.5, wctx=3): test 3.05 -> 2.55 (-0.51 [-0.66, -0.37]),
  3.90 -> 3.00 (-0.90 [-1.05, -0.74]); seed gap 0.85 -> 0.45. Without the gate the bias makes 6x more noise text
  (8 -> 50 chars/h); with it 0.
- one-pass (the live / replay path) is already better than windowed: test 2.69 / 2.79 % (vs 3.05 / 3.90), validation
  3.78 / 4.43 (vs 4.44 / 5.71). Space -0.5 / blank -1: test 2.51 (-0.18 [-0.25, -0.12]) / 2.53 (-0.26 [-0.35, -0.18]).
  False text (runs/falsetext/bias_op_*): plain 12 / 5 chars/h, biased 29 / 15 (exchange tokens 2.9 / 1.2 /h, 0 calls),
  biased + gate 0. The gate's CER cost in one-pass mode is not measured yet (windowed: +0.06 / +0.12).
Consequences: clip-CER tables measure the weaker (windowed) decoder; one-pass should be the headline. Not yet in
libdcwt / IonoSpotter and not yet on the contest replay.
User decisions 30 Dec: (1) libdcwt gets the bias, default 0, on only after the contest replay; (2) bias and word gate
are one package; (3) the bias is re-tuned per release model by the same pre-registered rule; (4) model adoption
reads one-pass AND windowed CER with equal weight (not worse on either). Done: dcwt_set_bias (511bc19; argmax only,
confidences / gate unbiased as in the stitcher). Queued behind the RC1 replay: runs/gate_op_cost.sh (one-pass gate
cost, pre-registered amendment 30 Dec 06:30).

**Evening 29 Dec (queue and replay).** RC1 second seed queued after RC1 (q7_m1b_rc1_s2, `--seed 2`; release = two
seeds picked on validation). Blind replay set grown (runs/skimmer/s4_preregistered.txt): 13 more 29 Nov slices (65
min, 20/40/80/160/15 m over the day, selected mechanically by Skimmer activity; all report), e04 / m1b_1p / tj_1p,
runs/replay_s4.sh (cores 10-15, ~midnight). runs/rc1_watch.sh replays RC1 and RC1 seed 2 on all 21 slices when each
has trained and writes runs/skimmer/rc1{,s2}_report.txt with the pre-registered sign test over s2 + s4
(`replay_merge_score.py --base A,B` scores several slice sets together).

**Seed spread of the trunc_join recipe (29 Dec 15:00): large.** q7_m1b_trunc_join_s2 (identical flags, `--seed 2`)
vs seed 1, `--prosigns`, padded: test +0.84 [+0.67, +1.02] (3.05 -> 3.90 %), validation +1.27 [+0.92, +1.62]
(4.44 -> 5.71 %); the quick bench separates them from 10k steps on (best 6.75 vs 8.45 %). Not the 10:05 simulator
install: train.py's exact stream (seeds 1, 2; 12 batches) is identical under the pre-change build (86bf45a) and the
new one, except one batch at a difficulty switch that differs old-vs-old too (prefetch race). q7_m1b's seed pair was
level (-0.05 test), so the truncation / join recipe is the seed-sensitive one, or seed 1 was a lucky draw.
Consequences: every 29 Dec single-seed verdict (kdkey +0.19, endpad -0.09, empty +0.03, nb +0.48, mr40 +0.32) and the
prosign cost (+0.16 / +0.20) are inside one seed spread: "not shown better", none "shown worse"; by the
pre-registered seed rule nothing was adoptable anyway, so no decision changes. For RC1 and later: compare against
both trunc_join seeds, adopt only beyond ~1 point or with two seeds each; the release candidate gets two seeds,
picked on validation and confirmed on test.

**int8 kernel (29 Dec, docs/KERNEL_PROFILE.md):** `dcws_set_int8` (AVX-VNNI dispatch variant, ARMv8.2 sdot, portable C
reference). Accuracy (emulation incl. QKV, q7_m1b_trunc_join): test +0.04 [+0.01, +0.07], validation +0.03 n.s.
Speed vs float: one channel ~2.3x (d96) / ~3x (d128), 16 channels per call ~1.3x (attention and element-wise work
then dominate). Teacher-output cache for distillation built (`--kd-cache-write` / `--kd-cache`, subnoise/kd_cache.py).

**Plan B (agreed 28 Dec 22:00): two short pilots, then teacher v2.** Queue after kdkey / tj_endpad / tj_empty / tj_nb
(~07:45): q7_m1b_tj_mr40 (trunc_join + `--short-win-ms 40`, real data cwm1_train_w12_running_pad6_mr40, rebuilding;
its first two channels verified identical to pad6), q7_m1b_trunc_join_s2 (seed 2: the pilot noise floor), then
teacher v2. runs/decide_v2.py (log runs/decide_v2.log) applies rules fixed in advance and enables teacher v2's line:
end-of-stream cue adopted when the end-rule agreement rises >= 0.03 with start and CER not worse; multi-resolution
adopted only when test and validation both improve with the interval excluding zero; key-down distillation's
verdict logged for RC1 (not enabled: if multi-resolution is adopted, RC1's unlabeled pool needs the extra channel).
**Multi-resolution input built** (`--short-win-ms`, FeatureConfig / ModelConfig short_win): a 40 ms Hann window
centred in the 80 ms frame, zero-padded (the same bins and hop), running-normalised on its own -> channels [L, gain,
L_short]; csim features_multires out of line (defaults byte-identical, 90 arrays), C vs Python < 1e-4
(tests/test_multires.py); decoders take [T, 22] (decoder.over_mag) in eval_offair / eval_bench / falsetext /
retune / edge tests / quick bench; the streaming kernel does not support it yet (export refuses).

**28 Dec evening.** Prosign pilot q7_m1b_trunc_join (scripts/edge_tests/prosign_test.py, 20 each): <AR> <SK> <BT>
<KN> <BK> <AS> decoded as their letter pairs 100 % (q7_m1b_trunc without prosign training 20-95 %); the run-together
head > 0.5 on 40/40 prosigns and 0/285 ordinary letter gaps -> prosigns stay in teacher v2 (cost +0.16 test, n.s. on
validation). **End-of-stream cue** (`--end-pad-s`, ModelConfig.end_pad): at a real stream end, past-the-end input
frames (log-magnitude 0, gain held) are appended and their outputs dropped; such models always evaluate one-pass
(Decoder: a stitcher's window ends are crops); kernel/flush support only if the pilot wins (export refuses
end_pad). Pilot q7_m1b_tj_endpad (= trunc_join + `--end-pad-s 0.5`) queued after kd256_unl_kdkey; its baseline
trunc_join one-pass (runs/offair/*trunc_join_op*, runs/edge_tests/rule_tj_op.md). Teacher v2 draft: band 3 s / 3 s.
**Station study calibrated** (scripts/station_study_calib.py, runs/station_study/calib_v3.md: synthetic CW with
known SNR / drift / Doppler spread / chirp / phase resets through the same pipeline): v1 had a percentile SNR biased
+3 dB low / saturating high, no drift removal below 10 dB (a 2 Hz/s drift read as coherence 0.16), and the wide
ordinary-day recordings included FT8 / beacons / digital modes. v2: SNR from marks vs letter/word gaps (median;
within ~1.5 dB, 3-20 dB), drift from 2 s block zoom spectra (exact to 2 Hz/s at 6 dB), IARU R1 CW sub-bands only;
within-mark coherence matches theory (10 Hz spread 0.95 / 0.45 / ~0.1 at 10 / 40 / 80 ms; 3 Hz 0.94 / 0.80 at
40 / 80); detection floor ~4 dB; chirp shorter than ~10 ms invisible. v1 numbers discarded.
**Station study v2 results** (runs/station_study/v2/report.md; contest 366 transmissions, ordinary days 55, strata
weighted equally) **and the simulator twin** (scripts/station_study_sim.py: the training sampler's scenes at full
difficulty through the same pipeline, 626 measured, runs/station_study/v2/sim_report.md), contest / ordinary / sim:
coherence at 80 ms weak (3-6 dB) 0.77 / 1.00 / 0.98, strong (>= 20 dB) 0.96 / 0.99 / 0.99; coh80 < 0.5: 8 / 4 / 10 %;
word gaps coherent (strong) 70 / 89 / 88 %; dit CV > 0.3: 10 / 0 / 10 %; dah/dit outside 2.5-4: 10 / 0 / 16 %; pitch
jitter > 3 Hz: 28 / 0 / 13 %; |drift| > 0.5 Hz/s: 8 / 4 / 13 %; >= 30 WPM: 44 / 13 / 21 % (WPM p50 28-32 / 22-25 /
15-20); long-term drift <= 0.17 / p90 1.25 Hz/min (sim: none). Reading: the simulator covers every measured hard
tail at an equal or larger share; two gaps -- (1) its speed mix is slower than contests (log-uniform 8-50 WPM,
straight keys capped at 28); (2) weak contest signals lose coherence moderately (~3 Hz spread equivalent) where the
sim's weak signals are mostly static -- but ordinary-day weak signals are fully coherent and contest jitter is high,
so this is probably crowding in the +-25 Hz band (pile-ups), not the ionosphere. Candidate single-change pilots after
teacher v2: a faster WPM mix; more near co-channel QRM. Drift and chirp modelling: no change needed.

**Pilots of 28 Dec vs q7_m1b (label-tuned, prosigns; test pad1 / independent validation pad1; letters-only in
brackets):** kd256 -0.15 / -0.45 (-0.24 / -0.42); **pad6** (real windows padded 6 dits, the data change alone)
-0.60 / -1.94 (-0.54 / -1.49); trunc (pad6 + trimming) -0.69 / -2.04 (-0.72 / -1.90); trunc_join (+ prosigns)
-0.53 / -1.84 (-0.62 / -1.76); rbal -0.16 / -0.36 (-0.14 / -0.28); kd256_unl -0.28 test (validation pending).
Paired: trimming vs pad6 -0.10 / -0.10 (not separable), letters -0.19 [-0.30, -0.08] / -0.41 [-0.74, -0.08]
(better); prosigns vs trunc +0.16 [+0.02, +0.29] / +0.20 (n.s.), letters +0.10 / +0.14 (n.s.): a small cost, to
be weighed against prosign output (prosign test pending). **Most of the gain is the padded real data** (the old
windows cut edge characters whose labels the model then learned to hallucinate or drop).
**Pilots of 29 Dec (rules fixed in advance, runs/decide_v2.log):** kdkey vs kd256_unl +0.19 [+0.07, +0.33] /
+0.13 (n.s.) -> rejected (RC1 without --kd-key). tj_endpad vs trunc_join one-pass -0.09 / -0.03 (n.s.), end-rule
agreement 0.891 -> 0.838 -> rejected (no kernel end_pad). tj_empty (--empty-prob) vs trunc_join +0.03 / +0.09 (n.s.);
false text already ~0 for trunc_join (no-signal audio: 0 calls/h, 8 chars/h; gated 0) and unchanged -> no gain, not
adopted. tj_nb (attention band 1 s back / 0.25 s ahead instead of 3 / 0.5) vs trunc_join: test +0.48 [+0.33, +0.65],
validation +0.54 [+0.19, +0.86] (worse), for only 10-12 % (float) / 14-17 % (int8) less kernel time at 1 and 16
channels (E-core, interleaved) -> rejected: the 3 s context is worth its cost, and attention is not the bulk of it.
tj_mr40 (+ a 40 ms window channel) vs trunc_join: test +0.32 [+0.18, +0.48], validation +0.51 [+0.15, +0.85] (worse)
-> rejected; teacher v2 enabled without it (band 3 / 3, trunc_join data, noise beds), then q7_m1b_rc1 (online KD;
the multi-resolution RC1 variant and its unlabeled pool build stopped, partial pool kept in ok1hra_unl_r_mr40).
**Look-ahead teacher q7_t256w_scr (band 3 s / 3 s, 75k) vs control q7_t256s_75k:** test pad1 -0.35 [-0.48, -0.22],
validation -0.44 [-0.73, -0.17], letters -0.13 / -0.27, bench -1.73 vs -1.50 dB; cut set +1.44 (no longer a
target under the trimming rule); emission timing compatible (median 0). -> teacher v2 band 3 s / 3 s.

**Trimming pilot q7_m1b_trunc (28 Dec 09:30; q7_m1b + real data cwm1_train_w12_running_pad6 + --trunc-prob 0.4
--aux-trunc 0.2; two changes, the control q7_m1b_pad6 without trimming is queued):** padded test (label-tuned,
prosigns) 2.89 % vs q7_m1b 3.59 % (-0.69 [-0.89, -0.50]), letters 1.56 vs 2.28 %; independent validation 4.24 % vs
6.28 % (-2.04 [-2.61, -1.44]; kd256 -0.45), letters 2.76 vs 4.66 %. Cut test 32.3 % (+23): by design (clips cut ~1
dit from the marks, the rule drops the edge characters). Edge rule (scripts/edge_tests/rule_test.py, 60 per lead,
runs/edge_tests/rule_trunc.jsonl): start exactly as agreed (0-1.5 dits: 0 % decoded, flag 1.00; 2.5-4.5: 100 %,
flag 0.88-1.00; >= 6: 100 %, flag <= 0.01; inside a character: 0 %, 1.00). End weak: 0-1.5 dits 22-30 % decoded,
flag 0.56-0.75; 2.5-4.5 flag 0.42-0.63; >= 6 flag 0.08-0.12. Hypothesis: the stream end is only implicit (fewer
future frames), the start explicit (no history); candidate fix an explicit end-of-stream input (flush appends
frames flagged past the end), a pilot.

**Matched control q7_t256s_75k (28 Dec 06:36):** padded (label-tuned, prosigns) 3.37 % vs q7_t256s (250k) 3.15 %,
cut 8.31 vs 7.57 %, bench -1.50 vs -2.13 dB: the extra 175k steps are worth ~0.2 padded points and ~0.6 dB, so a
full-length teacher v2 is justified. The yardstick for q7_t256w_scr (evaluations running).

**Emission timing of teachers (28 Dec 06:00, scripts/edge_tests/emit_timing.py, 12 shards of real OK1HRA windows,
runs of >= 3 agreed characters, ~6,300 characters each):** onset frame offset vs q7_m1b (30 ms frames; + = later):
q7_t256s_75k mean -1.9 (median -1), q7_m1b_kd256 -2.5 (-2: distillation transfers the teacher's timing),
q7_t256w_scr (3 s look-ahead) +1.1 (median 0, p90 +4), q7_t256f_scr (full context) +4.5 (median +3). The 3 s
look-ahead teacher's timing is compatible with frame-level KD; the full-context one's is not.

**Teacher screen q7_t256f_scr (full context, d256 x 6, ff 1024, 4 heads; 75k steps) — rejected (28 Dec 00:45):**
padded test (label-tuned, prosigns scored) 4.50 % vs q7_t256s 3.15 % and q7_m1b 3.59 %; cut 18.0 % vs 7.6 %;
synthetic bench -1.18 dB vs dcw2n (q7_t256s -2.13, q7_m1b -1.14); it lagged q7_t256s at equal steps all the way
(quick bench 8.3 vs 6.2 % at 64k, its learning rate already decayed). Full context is not the lever; the matched
control q7_t256s_75k and the look-ahead variant q7_t256w_scr (band 3 s / 3 s) finish the teacher question.

**cw-morse1 cut clips under the rule (scripts/edge_tests/real_rule.py):** the dataset cut every clip about one dit
from its first and last mark (test: median 51 / 52 ms, median dit 50 ms), so under the agreed rule every clip's
first and last symbol is undecidable: the "as cut" test lies wholly in the "do not decode" zone. Decoders print the
undecidable first / last symbol anyway: e04 94 / 95 %, CWformer 92 / 94 %, q7_m1b 94 / 88 %, kd256 94 / 90 %,
q7_m1a 85 / 77 %. Not a target; the padded test and the synthetic sweep in dits are.

**Prosigns (27 Dec evening; scripts/edge_tests/prosign_test.py):** run-together prosigns, synthetic: DeepCW prints
letter pairs (AR SK BT KN BK 100 %, AS as A / L), CWformer its own tokens (+ <SK> = <KN> <AS>; BK as '-'), DeepFist
mostly wrong letters, ours nothing (cw-morse1's 2,314 train tags were deleted from the labels; the simulator sends
SK / KN / AR / BK as letters with a gap). cw-morse1 test, padded, label-tuned, prosigns scored as letter pairs:
e04 6.88 % (38 / 100 copied), CWformer 6.53 % (89 / 100), q7_m1b 3.71 % (0 / 100; 2.96 % with tags deleted),
kd256 3.55 %. **Decision (user):** letter pairs in the text (alphabet unchanged) plus a "joined" head (a character
that follows the previous one without a letter gap; the decoder prints <AR> etc.). Real shards rebuilt with the
tags as letter pairs and every join stored (label index, output frame from the annotated marks); the simulator's
run-together prosigns and the joined head are the next pilot after q7_m1b_trunc.

**Taught truncation (27 Dec evening; user: pre-roll will exist but cannot be relied on):** simulator `trunc_rule`
(labels: a character with < 2 dits of silence to the window edge, or to a cut neighbour, is not labelled; the
first / last labelled word is truncated with < 5 dits), `--trunc-prob` scenes whose window cuts the transmission
anywhere, and a word-completeness head (`--aux-trunc`: two logits per frame, start / end truncated; BCE on the
first / last word's frames, real rows masked). Real cw-morse1 shards rebuilt with >= 6 of the clip's dits of
padding on both sides (`prep_real_clips.py --min-pad-dits 6`, no edge placement), so their words are complete
under the rule. Pilot **q7_m1b_trunc** (q7_m1b + 40 % cut scenes + head 0.2, padded real shards) queued after
q7_t256w_scr (~04:35 Monday, behind a wait on the shards). Scored by `scripts/edge_tests/rule_test.py` (lead / tail
in dits against the rule) plus the usual padded test, validation recordings and false text.

**Evaluation finding (27 Dec):** in 153 of 5,556 cw-morse1 test clips (2.8 %) the front end's strongest peak is
another station, > 40 Hz from the labelled tone, and every decoder copies that one (~100 % CER there): ~20 % of cut
and ~42 % of padded errors. Re-scored with the front end on the labelled station (`eval_offair --tune label`,
`scripts/offair_retune.py`; a skimmer gives each signal its own channel), CER cut / padded:

| | tuned to peak (as before) | tuned to label |
|---|---|---|
| e04 | 7.9 / 8.8 % | 6.0 / 7.0 % |
| q7_m1b | 10.4 / 4.9 % | 8.6 / 3.0 % |
| q7_m1b_s2 | 10.7 / 4.9 % | 8.9 / 2.9 % |
| q7_m1b_kd256 | 9.1 / 4.8 % | 7.3 / 2.8 % |
| q7_m1b_mr | 9.2 / 4.9 % | 7.4 / 2.9 % |
| q7_t256s | 8.8 / 4.5 % | 7.0 / 2.5 % |
| CWformer (own front end, ignores our tuning) | 4.3 / 6.5 % | 4.3 / 6.5 % |

Paired against q7_m1b (scripts/offair_compare.py: same clips, 95 % block bootstrap over 224 blocks of 25 consecutive
clips; the test split is only 3 recordings), label-tuned, CER difference in points:

| | cut | padded |
|---|---|---|
| q7_m1b_s2 (seed 2) | +0.34 [+0.11, +0.58] | −0.06 [−0.19, +0.09] |
| q7_m1b_kd256 | **−1.27** [−1.56, −0.96] | **−0.16** [−0.29, −0.04] |
| q7_m1b_mr | **−1.21** [−1.70, −0.75] | −0.07 [−0.22, +0.08] |
| q7_t256s (teacher) | −1.63 [−2.09, −1.21] | −0.46 [−0.61, −0.31] |

Seed 2 alone moves cut CER by 0.34 (outside its clip-sampling interval): training-run spread is the stricter
yardstick. kd256 and mr pass it on cut clips by ~4x; on padded clips only kd256 is beyond clip noise, by about
the size of the seed spread.

Second, independent check (27 Dec): the validation clips of the 13 recordings that have no train clips
(`eval_offair --split validation --exclude-train-recordings --tune label`; 1,915 clips, 11,579 characters; the
other 2 validation recordings, 3,281 clips, are shared with train and not independent), paired against q7_m1b
(block bootstrap, blocks of 10):

| | padded CER | diff | cut CER | diff |
|---|---|---|---|---|
| e04 | 9.59 % | +5.26 [+4.45, +6.07] | 8.38 % | +1.75 [+0.89, +2.53] |
| q7_m1b | 4.34 % | | 6.62 % | |
| q7_m1b_s2 (seed 2) | 4.26 % | −0.08 [−0.36, +0.19] | 7.65 % | +1.03 [+0.56, +1.53] |
| q7_m1b_kd256 | **3.90 %** | **−0.43** [−0.72, −0.16] | 6.30 % | −0.32 [−0.68, +0.06] |
| q7_m1b_mr | 4.08 % | −0.26 [−0.57, +0.04] | 6.87 % | +0.25 [−0.18, +0.70] |
| q7_t256s (teacher) | 3.58 % | −0.75 [−1.07, −0.45] | 6.07 % | −0.55 [−1.00, −0.12] |

Verdict: online KD from q7_t256s is a gain on padded audio in both independent sets (test −0.16, validation
−0.43), beyond seed spread. q7_m1b_mr's gain does not reproduce (validation: within noise). Cut-clip CER varies
strongly with the training seed (1.03 points here, 0.34 on test): use padded CER, calls and false text for
decisions, cut clips only with two seeds. A stronger teacher is the lever (the student closes about half the gap
to q7_t256s).

Rankings unchanged; differences between models are clearer (padded q7_m1b 3.0 vs kd256 2.8 vs teacher 2.5).
Comparisons with CWformer stay on the peak columns (or both tuned alike). `scripts/collect_report.py` shows both;
runs/retune_watch.sh re-scores each queue job after its evaluations.

**Morning 27 Dec** (q7_m1b variants, each a single change; q7_m1b_s2 = seed 2, the spread):

| | cut | padded | calls cut / padded | bench vs e04 | false calls / reports per h (noise rec.) |
|---|---|---|---|---|---|
| q7_m1b | 10.4 % | 4.9 % | 84.5 / 94.2 % | −1.14 dB | 0.0 / 3.6 |
| q7_m1b_s2 (seed 2) | 10.7 % | 4.9 % | 85.4 / 95.0 % | −0.95 dB | 0.0 / 1.8 |
| **q7_m1b_kd256** (online KD, q7_t256s) | **9.1 %** | **4.8 %** | **88.9** / 95.0 % | **−1.57 dB** | 0.0 / 1.8 |
| **q7_m1b_mr** (layer rates 1,2,2,1) | **9.2 %** | 4.9 % | 87.5 / **95.1 %** | **−1.56 dB** | 0.0 / 3.6 |

- Both changes beat the seed spread (cut −1.2 to −1.5 points, bench −0.4 dB); padded CER is flat. KD from a
  teacher that is better on real air works (q7_m1b_kd from q7_t128s did not). q7_m1b_mr is 4 layers (2 at half
  rate) against q7_m1b's 3: 619k vs 439k parameters, the same CPU (measured on the optimised kernel, which runs
  rate-2 layers: 0.459 vs 0.447 ms per channel-second, equal instruction counts), more state (1.26 vs 0.82 MB per
  channel). The gain may come from the fourth layer, not the rates: q7_m1b_l4 (4 full-rate layers) queued.
- Where the cut-clip gain is (4,438 test clips of >= 3 characters): last character wrong 23.5 % (q7_m1b; seed 2
  the same) -> 16.1 % (kd256) / 17.0 % (mr); interior CER 10.3 -> 8.8 / 9.0 %; first character 15.1 -> 14.0 /
  13.8 %. Padded clips are flat, so the gain is robustness to audio that starts or stops at the signal (no noise
  around it, the running normalisation still warming up). It counts in a skimmer whose channels open at the onset
  without pre-roll or end without a flush after silence; with ~1 s of pre-roll and a flush it is small.
  IonoSpotter keeps a ~2 s pre-roll ring (src/engine/decode_cw_v2.c, "squelch attack fix") and 12 s of history in
  its DeepCW stitcher: fed to dcws at channel open, deployment is closer to the padded test, where all three are
  equal. The padded test, calls and false text stay the deciding numbers for M1.
- Queued their combination, **q7_m1b_mr_kd256**, before q7_gru_b (queue ends ~06:00 Monday).

**Evening 26 Dec:**
- **q7_m1a_kd** (online KD from q7_t256s): synthetic bench −0.24 dB vs q7_m1a, fewer false exchange tokens on noise
  (1.8 vs 7.2 per hour), but no change on real air (cw-morse1 12.2 / 5.5 % vs 12.1 / 5.4 %).
- **GPU benchmark (clean)**: full-context d256 x 6 teacher 218 samples/s (20 h for 250k steps); d384 x 8 only at
  batch 32, 99 samples/s (45 h); FlexAttention / CUDA graphs no help at these sizes (TEACHER_PLAN.md table).
- **Built**: precomputed teacher posteriors (`scripts/kd_posteriors.py`, `--kd-posteriors`; top 8 + spread tail,
  no GPU needed) and recorded noise beds (`scripts/ok1hra_noisebed.py`, `--noise-bed`; OK1HRA band noise in place
  of the white floor, calibrated, default scenes byte-identical). Pilots q7_m1b_bed and q7_m1b_unl queued Sunday.
- **q7_tcn** (causal TCN, 0.5 s look-ahead, 36k parameters): not competitive. cw-morse1 13.7 / 9.7 % (q7_m1b
  10.4 / 4.9 %), calls padded 84.8 vs 94.2 %, bench 1.4 dB worse than e04 (q7_m1b 1.1 dB better). Dropped as an M1
  candidate at this size. q7_gru (~8 h at 330 samples/s) moved to the end of the queue as q7_gru_b.
- **q7_m1b_kd** (online KD from q7_t128s, a teacher worse than the student on real air): padded unchanged, cut
  worse (12.3 vs 10.4 %, lost last characters). Distil only from a better teacher: q7_m1b_kd256 (q7_t256s) running.
- Noise beds v1: 10,300 (all bands; ~5 % strongly impulsive: real broadband clicks and short off-centre bursts, no
  recording artefacts). Watchers extend the unlabeled pool, its posteriors and beds v2 as IQ lands.

## Where we stand

| cw-morse1 test split (real air, 5,556 clips) | e04 | run16_real (d128) | q7_m1a (d64 window) | **q7_m1b (d96 streaming, one pass)** | CWformer |
|---|---|---|---|---|---|
| CER as cut | 7.9 % | 13.2 % | 12.1 % | 10.2 % | **4.3 %** |
| CER padded 1 s | 8.9 % | 5.6 % | 5.4 % | **4.7 %** | 6.5 % |
| callsign copies (multiset matching), padded | 92.8 % | 93.7 % | 94.3 % | **94.9 %** | 91.7 % |
| CPU (pinned P-core cycles / channel-second) | 2.2-2.5 M | 4.1 M (d128) | 1.4 M | 2.3 M | (large) |

**Update 2026-12-26 afternoon.**
- **Why call labels hurt, and the fix.** Partial CTC summed over the call's spans, each with blank edges, so a
  frame next to the call counted twice (free wildcard + edge blank weighted by P(blank)): the objective rewarded
  blanks everywhere outside the call, and (edges or not) extra copies of the call, since it is not normalised.
  q7_m1a_calls printed only the call on harvest windows (shorter output on 2,066 of 2,135). New default for
  call-labelled rows: **contains-CTC**, -log P(the output contains the call) over all CTC paths
  (`subnoise/contains_ctc.py`, C fast path, = brute force). Fine-tune A/B from q7_m1a (3,000 steps, 30 % call
  rows): old loss cw-morse1 padded CER 14.0 %, calls 64 %; contains-CTC 5.2 %, calls 96.0 % (base 4.8 / 95.7 %).
  Sunday job q7_m1b_cons uses it with the tier-2 labels.
- **IonoSpotter's 16 ms channel frames are fine**: q7_m1b on an emulated IonoSpotter channel (250 Hz, 20-point DFT,
  16 ms hop) 4.94 % vs 4.90 % at 15 ms vs 4.88 % on our front end (cw-morse1 test, 1,852 clips;
  scripts/frontend_hop_check.py). No fine-tune needed at usual speeds; >= 30 WPM not yet measured well.
- **Spot policy on 120 hours of IonoSpotter's live e04 words** (ordinary days, RBN referee;
  scripts/words_policy.py): the known-call list does not help outside contests (it comes from contest logs);
  the current policy is on the frontier there. Contest: the recall point; everyday: the current policy.
- **Sunday jobs** queued after q7_m1b_mr: q7_m1b_s2 (seed 2), q7_m1b_cons, q7_m1b_empty (empty windows: d64
  cut 12.1 -> 11.0 %, padded 5.4 -> 5.3 %), q7_m1b_nb (attention 1 s / 0.25 s). q7_m1a_elem was worse (6.0 %).

**Update 2026-12-26 morning.**
- **Contest replay over 8 slices** (29 Nov, held out; 20 m ×4, 15, 40, 80, 160 m; runs/skimmer/s2_*), scored by
  `scripts/spot_policy.py` on joined text with the same transmission count for every decoder (the replay's own
  "policy" row counted timed chunks of windowed decoders as extra transmissions, favouring them over one-pass) and
  refereed by CW Skimmer + RBN **and the CQ WW 2026 public logs** (a spot is on air if its call is in a QSO line
  within ±1.5 kHz, ±3 min): **e04, run16_real and q7_m1b are level** (CW Skimmer recall on the 4 report slices,
  current policy: 241 / 253 / 246 of 454; false 552 / 489 / 465 per hour). The M1 finding stands: better on
  clips, level on contest audio, same CPU.
- **The spot policy is worth far more than the model.** With a known-call list from the 2005-2025 CQ WW logs
  (a MASTER.SCP stand-in, nothing from 2026), held out (tune and report slices fixed beforehand,
  runs/skimmer/s2_split.txt; the two points below picked from the tune frontier, s2_frontier.txt), e04:
  current 241 recall / 552 false per h / 90 busts; **precision point** (known call 2 transmissions, others 3):
  231 / 219 / 32; **recall point** (known call 1 transmission + rival suppression, others 4): **375 (83 % of CW
  Skimmer's calls)** / 1,047 / 190. Same pattern for run16_real and q7_m1b. IonoSpotter live: 165 / 42 / 8.
- **Tier-1 call labels hurt** (q7_m1a_calls vs q7_m1a, cw-morse1 test): padded CER 5.4 → 7.1 %, calls 94.3 → 83.3 %;
  the model drops word spaces and short words ("CQ TEST DE N5 EE" → "CQ TEST DEN5"), worst at high SNR. On contest
  replay slices it is barely better (policy recall 95 vs 93 of 172 on 20 m). Not used further until the cause is
  understood; the tier-2 drafts (q7_m1b_calls / q7_m1b_cons in runs/q7_jobs.txt) stay commented out.
- **Tier-2 labels**: 25,059 consensus fragments (31 % of the harvest; 74 % only call / CQ / TEST, 8 % with 5NN),
  window and running-norm shards (`ok1hra_cons_{w,r}`).
- **Training speed**: no host sync per step and the post-job bench on the CPU (C kernels, `--decode-workers`; queue
  runner v2): d64 jobs ~1,450 → ~1,680 samples/s and no 40-min GPU sharing after each job (~1.7 h per 150k job).
- **OK1HRA downloads** allowed at any time (owner shapes his uplink): the remaining CQ WW IQ is downloading, 20 m and
  40 m first.
- **IonoSpotter integration notes**: docs/IONOSPOTTER_INTEGRATION.md (lifecycle, word events, front-end 16 vs 15 ms
  hop to measure, ISAs, licences).

**Update 2026-12-25 evening.**
- **q7_m1b** (d96 streaming conformer, real clips in training) is the best single model on real air, at e04's
  CPU. The one-pass streaming decode (as IonoSpotter would run it) is slightly better than windowed (padded 4.9 →
  4.7 %, calls 94.2 → 94.9 %). With the word gate 0.5 + 3 s its false text is 0 / 0 per hour (as e04);
  one-pass false text: runs/falsetext/m1b_onepass.
- **The whole live decoder runs in C**: libdcws (streaming kernel) + libdcwt (`engine/kernel/stream/dcwt.c`,
  text decoding with word-gap rules and word gate; reference `subnoise/stream_text.py`). Same text as the
  evaluation's decoding (tested on synthetic and real streams), ~10× less CPU than the PyTorch path.
  `eval_offair ...@kernel,onepass`.
- **Ensemble** (`subnoise/ensemble.py`): confidence-based per-over choice q7_m1b / CWformer padded **3.45 %**
  (singles 4.46 / 5.80 %; text-only choice 5.00 %; oracle 2.11 %).
- **Multirate conformer** (`--layer-rates 1,2,2,1`): in training, PyTorch streaming and both C kernels (exact);
  d96 4 layers costs the same as d96 3 layers (5.74 vs 5.72 M instructions / channel-second). Job q7_m1b_mr queued.
- **Blind contest replay** (20 m CQ WW, 119 CW Skimmer calls; joined text per transmission): q7_m1b as the live
  one-pass C decoder raw 113 / decoded twice 102 / policy 70 (busts 12), e04 117 / 104 / 71 (9), run16_real
  114 / 107 / 75 (17). On the contest band q7_m1b is **level with e04, not better**: its cw-morse1 lead comes from
  short clips. Fair scoring needs the joined text (live timed commits split calls across chunks: q7_m1b's live
  score was 99 raw). The replay's `@full` mode (one bin for the whole transmission, plain greedy) is not the live
  decoder and understates every model; `@kernel,onepass` is.
- **Second pass over whole transmissions** with windowed models: no gain (they lose word spaces over contexts far
  longer than their 12 s training windows; call extraction inside glued tokens recovers only part).
- **Tier-2 labels** (`scripts/ok1hra_consensus.py`): consensus fragments for the harvested windows (~32 % yield).

- **Stage A (real clips in training) adopted**: run16_real vs its simulator-only control run16_sim: test cut 15.4 →
  13.2 %, padded 7.7 → 5.6 %, validation padded 7.8 → 4.5 %; bench −0.01 dB (no loss). Real data is in every pending
  queue-7 job (window shards `cwm1_train_w12`, running shards `cwm1_train_w12_running`).
- **Farnsworth training dropped** from the pending jobs: run16_fw fixed the Farnsworth bench group but hurt real air
  (padded 7.7 → 9.0 %): it merges real operators' words (spaces 0.78× reference). cw-morse1's own references space
  long-gap letters ("J R K"), so text-level space removal loses CER by the labelling convention; slow senders are
  handled at call extraction (despace) instead.
- **Word gate**: the pre-set rule (lowest threshold with false text ≤ e04's, calibrated on validation) picks
  **0.6 + 3 s**; test (reported once): run8 6.9 %, 0.6+3 s 7.0 %, 0.5+3 s (user's earlier choice) 7.0 %; 0.5 leaves
  0.6 exchange-shaped false tokens / h, 0.6 reaches e04's 0. **User decides.**
- **Blind skimmer replay** (scripts/skimmer_replay.py, OK1HRA IQ, held-out 29 Nov 20 m, 5 min, 119 CW Skimmer
  calls): e04 and run16_real level (decoded twice: 104 vs 107 calls, ~45 % confirmed); spot policy is the weak part.
- **OK1HRA spotted-call recall** (v2, 1,080 spots): e04 83 %, run8 82 % (10-19 dB: 77 vs 75 %).
- **Ensembles**: oracle best-of(run16_real, CWformer) per clip padded 3.1 % (singles 5.8 / 6.3 %); a text-only
  per-clip selector 4.5 % (−21 %); a confidence-based selector is running (runs/ensemble/conf_v1).
- **Kernels** (docs/KERNEL_PROFILE.md): pinned P-core counts per channel-second on real air: e04 window kernel
  2.2-2.5 M cycles (0.58 ms); our streaming kernel d64 1.4 M (0.6×), **d96 2.3 M (≈1.0×: at budget, not under)**,
  d128 4.1 M (1.8×). Evaluation can run through the kernels (identical results, `@kernel`, `kernel:<blob>`).

## Running (local; logs in runs/, gitignored) — 27 Dec 17:00

- **Queue 7** (`runs/q7_runner2.sh`, jobs `runs/q7_jobs.txt` reread before each job, `runs/queue7.log`): done
  through q7_m1b_unlp. Running **q7_t256f_scr** (full-context d256 x 6 teacher screen, 75k steps, 212 samples/s,
  ~22:35 + evaluations), then q7_t256s_75k (matched control, ~01:35), q7_m1b_rbal (recording balance, ~04:00),
  q7_m1b_kd256_unl (online KD + unlabeled rows, ~08:30), q7_m1b_empty, q7_m1b_nb (~13:30 Monday). Commented out:
  q7_m1b_mr_kd256, q7_m1b_l4, q7_gru_b, KD seed 2; Monday drafts q7_t256f (full teacher) and q7_m1b_kdf (student).
- `runs/retune_watch2.sh`: each finished job re-scored with the front end on the labelled station (test) and
  evaluated on the independent validation recordings (`runs/offair/valclean_pad{0,1}_label_<job>`).
- `runs/pool_watch.sh` (unlabeled pool + q7_t256s posteriors, 72+ shards, 175k windows), `runs/bed_watch.sh`
  (beds_v2, 13k beds), downloads (4 lanes), `runs/pin_cores.sh`.

## Open decisions for the user (updated 27 Dec evening)

1. **Teacher:** the screen lags q7_t256s at equal steps so far (19:00); q7_t256w_scr (band 3 s ahead, single change)
   added. If a variant beats its matched control q7_t256s_75k on the label-tuned test and validation
   recordings (Monday ~02:30), start the full run (`#train q7_t256f` draft: 250k steps, ~20 h, noise beds 0.5)
   and then the distilled student (`#train q7_m1b_kdf`); otherwise d384 / renting is not worth it yet.
2. **Broad text:** better on cut test clips, calls, false text and the synthetic bench, but worse on padded audio
   of both HDSDR recordings (validation +0.35 / letters +0.46). Keep it out (real-air accuracy) or in at a lower
   share (less contest / English bias)? Not in any queued job now.
3. **Noise beds:** recommended (decoding neutral, false text on independent noise recordings 47 -> 9 chars/h);
   in the drafts for the full teacher and the student.
4. **M1:** q7_m1b (d96 streaming) + online KD; q7_m1b_kd256_unl (KD + unlabeled OK1HRA rows) is the queued
   candidate (~08:30 Monday). Multirate (q7_m1b_mr) not adopted: same CPU, gain did not reproduce.
5. **IonoSpotter integration** of the streaming kernel: now one x86 library (AVX2 / SSE2 at load), NEON on AArch64
   and 32-bit Raspberry Pi OS (parity under qemu), 0.82 MB per channel, 16 ms hop measured harmless (~0.1 point),
   2-3 s pre-roll needed. Remaining on our side: the word-event API (shapes IonoSpotter's interface: your call),
   device numbers from the benchmark pack (a Pi and a phone), float16 K/V (halves memory; needs a CER check).
6. **Word gate:** 0.6 + 3 s (rule) or 0.5 + 3 s (unchanged).
7. **More independent real recordings:** every verdict rests on ~4 large recordings (cw-morse1 test 3 + 1
   validation recording). Labelled recordings from other stations would firm up all decisions.

## Next (agent)

Read the running results; multirate conformer code; refine the replay's spot policy and per-station segmentation
(the second pass per detected exchange); tier-2 consensus labels for the harvest; Monday report.
