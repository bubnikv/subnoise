# Teacher and distillation plan (draft 2026-12-26, benchmarks filled in 18:15)

Direction agreed with the user on 2026-12-26: a large teacher trained on the widest valid synthetic data (plus the
labelled real clips we may use), then small deployable students distilled against large amounts of real,
unlabeled air (OK1HRA's recordings and others). Call-sign-only labels, station dictionaries and contest-specific
spot policies are parked: they bias development towards contest traffic and measure the skimmer system, not the
decoder. Evaluation stays dictionary-free and broad.

## What exists (2026-12-26)

| piece | where | state |
|---|---|---|
| broad text generator: structural call signs (no list), ragchew, pile-ups, 10 contest exchange types, POTA / SOTA / WWFF / IOTA, locators, EN / DE / CZ, abbreviations, numbers, non-words, code groups | csim/src/text_broad.cpp, `--broad-text-prob` | built, default scenes byte-identical; pilot job q7_m1b_broad (0.5) queued for Sunday |
| unlabeled real windows from any IQ (blind line detection, any sample rate) | scripts/ok1hra_unlabeled.py → derived/ok1hra_unl_r | extracting from the IQ on disk; grows with the downloads |
| distillation rows without text (teacher posteriors only) | train.py `--teacher --kd-data --kd-frac` (row kind 2) | built, tested, CPU smoke run |
| distillation on simulator and labelled rows | train.py `--teacher` (KL at temperature T on every row) | used by q7_m1a_kd / q7_m1b_kd / q7_m1b_kd256 (results Saturday / Sunday) |
| FlexAttention training path | `--flex` | equal arithmetic, but no faster in clean per-process runs (table below); not used |
| training-step benchmark | scripts/bench_train_step.py | clean results below (window 2, 26 Dec 17:52-18:08) |
| precomputed teacher posteriors | scripts/kd_posteriors.py, train.py `--kd-posteriors TAG` | built, tested; top 8 classes + the rest spread evenly (within 3.8 % of the dense loss at T = 2 on real windows); 33 windows/s on 4 E-cores, no GPU; q7_t256s posteriors being computed for the pool |
| recorded noise beds | scripts/ok1hra_noisebed.py, train.py `--noise-bed --noise-bed-prob` | built, tested, default scenes byte-identical; quiet lines of OK1HRA's IQ (no keyed signal within +-75 Hz) scaled to the white floor's median; paired q7_m1b CER on beds vs white within 1.7 points per SNR band; beds_v1 being extracted |
| pilots of both | queue: q7_m1b_bed, q7_m1b_unl (after q7_m1b_broad, Sunday) | single changes against q7_m1b |
| downloads | download/ lanes cq_a, cq_b (CQ WW IQ), ord (Dec 18 / Dec 3 / Oct 15-18 ordinary days, 410 GB), labels | running, any time of day (OK1HRA's permission) |

## Teacher

- **Full context, not streaming**: the teacher never runs live, so it sees the whole 12 s window in both directions
  (no attention band, no latency limit). The present d256 streaming teacher (q7_t256s: cw-morse1 cut 8.8 %, padded
  4.5 %, calls 95.5 %; our best real-air model) is the baseline to beat.
- **Size within 6 GB** (training step alone, bf16, torch.compile; window 2, each variant in its own process):

  | model | params | batch | samples/s | peak GiB | TFLOPS | 16 M samples (250k x 64) | 4.8 M (75k screen) |
  |---|---|---|---|---|---|---|---|
  | q7_m1b (d96 streaming, for scale) | 0.44 M | 64 | 1,096 | 0.55 | 1.8 | 4 h | 1.2 h |
  | q7_t256s (d256 streaming) | 3.0 M | 64 | 441 | 1.3 | 3.8 | 10 h | 3 h |
  | t256f: d256 x 6, full context, relative positions | 9.1 M | 64 | 218 | 2.8 | 5.4 | 20 h | 6 h |
  | t256fa: the same, absolute positions (flash attention) | 9.1 M | 64 | 235 | 2.7 | 5.8 | 19 h | 5.7 h |
  | t384fa: d384 x 8, full context, absolute positions | 27 M | 32 | 99 | 3.0 | 7.1 | 45 h | 13.5 h |
  | t384f: the same, relative positions | 27 M | 32 | 91 | 3.1 | 6.5 | 49 h | 15 h |

  d384 x 8 does not fit batch 64 in 6 GB (out of memory); batch 32 does. FlexAttention and CUDA graphs give nothing
  at teacher sizes (Flex fails to compile with the full-context relative bias; graphs +0 %). Online distillation
  costs what the table says: q7_m1b_kd trained at 730 samples/s with q7_t256s online against ~1,450 without.
- **Choice**: screen t256f (relative positions, as every model that works for us) for 75k steps (~6 h); d384 x 8
  only if t256f clearly beats q7_t256s and the curve is still falling (a full d384 run is ~2 days here: the case
  for renting, synthetic-only pretraining).
- **Data**: simulator with the broad text (share set by the q7_m1b_broad pilot), all impairments, AGC
  augmentation; the cw-morse1 training clips (real, labelled; local only) at 25 %; recorded noise beds from
  OK1HRA's IQ under part of the synthetic scenes (share set by the q7_m1b_bed pilot).
- **Checks before a long run**: a 75k-step screen of each candidate on cw-morse1 validation and the bench.

## Distillation

- Student: the M1 candidate (q7_m1b's d96 streaming conformer, or what Sunday's jobs pick), trained on simulator
  rows (CTC + KD), labelled real rows (CTC + KD) and unlabeled OK1HRA rows (KD only).
- Teacher cost: an online teacher halves the student's speed (q7_m1b_kd: 730 against ~1,450 samples/s with
  q7_t256s). Built instead: the teacher's posteriors precomputed once for the unlabeled pool (top 8 classes per
  frame + the rest spread evenly: 9.6 KB a window, 300k windows = 2.9 GB in memory; 33 windows/s on CPU), train.py
  `--kd-posteriors`; the online teacher stays optional for the other rows.
- First evidence (26 Dec): q7_m1a_kd (d64, KD from q7_t256s on simulator + labelled rows) gained 0.24 dB on the
  synthetic bench and fewer false exchange tokens on noise, but nothing on real air (cw-morse1 cut 12.2 / padded
  5.5 % against 12.1 / 5.4 %). The gain on real air has to come from real windows the student does not already
  have labels for: q7_m1b_unl tests exactly that.
- q7_m1b_kd (d96 streaming, online KD from q7_t128s): padded CER unchanged (4.9 %), calls padded 95.2 vs 94.2 %,
  but cut clips worse (12.3 vs 10.4 %; last character wrong or missing in 34 vs 24 % of clips). The teacher was
  worse than the student on real air (q7_t128s: cut 20.6 %, padded 9.9 %, last character missing in 49 %) and the
  student took over its weakness. Rule: distil only from a teacher that beats the student on the real-air tests
  (q7_t256s does: q7_m1b_kd256 is the fair test of online KD).
- Two forms for the unlabeled rows: frame-level KL to the stored posteriors (`--kd-mode kl`, q7_m1b_unl) and
  CTC on the teacher's greedy transcript with a confidence gate (`--kd-mode pseudo`, q7_m1b_unlp; ~47 % of the
  pool passes 0.8 with q7_t256s). The pseudo form does not depend on the teacher's emission timing, which a
  full-context teacher may place where a streaming student cannot.
- Gate calibration (26 Dec, 23:30): q7_t256s on 1,334 cw-morse1 test clips framed as pool windows (12 s, shaped
  noise padding, running norm). Confidence orders accuracy: CER 98 % under 0.5, 21 % at 0.8-0.9, 6.6 % at 0.9-0.95,
  2.6-2.8 % above 0.95 (the floor: reference and segmentation noise). Gate 0.8 keeps 97.8 % of these clips at 3.4 %
  CER, gate 0.9 keeps 95.1 % at 3.0 %. The pool is much harder: of 155,654 windows, 34.7 % pass 0.8, 28.1 % pass
  0.9 and 19 % pass 0.95. q7_m1b_unlp stays at 0.8 (54k windows); 0.9 is the follow-up if pseudo labels help.
- Ceiling: a student reaches its teacher at best; the teacher's errors on real air are inherited, so the teacher
  keeps the real labelled data and the strongest settings (full context, size). Its frame posteriors are the
  target, so no beam search or language model is involved.

## Evaluation (unchanged rules)

cw-morse1 held-out test recordings (cut and padded), the synthetic bench, false text on noise, contest and
ordinary-day replays of OK1HRA IQ (held out from the unlabeled pool and the noise beds: 29 Nov, the CQ WW
replay slices, and 17 Oct, the 20 / 30 / 40 m evening session 20:17Z of the October set, the ordinary-day test). No station
lists or spot policies in decoder comparisons.

## Evidence on 27 Dec (docs/STATUS.md)

- Online KD from q7_t256s (q7_m1b_kd256) is the one robust gain: padded CER −0.16 points on the test split and
  −0.43 on the independent validation recordings (label-tuned, paired block bootstrap), beyond seed spread. The
  student closes about half of the gap to its teacher (teacher −0.46 / −0.75): a better teacher is the lever.
- q7_m1b_mr's gain did not reproduce on the validation recordings. Broad text (q7_m1b_broad, 0.5) helps on cut
  test clips (−1.10), calls, false text and the bench, but padded CER on the validation recordings is worse (+0.35):
  not in the teacher screen. Noise beds (q7_m1b_bed, 0.5): decoding neutral on every recording, false characters
  on independent receiver-noise recordings 47 -> 9 per hour, calls +0.9: for the full teacher run and students.
- Evaluation: the cw-morse1 front end tuned to the strongest peak copied another station in 2.8 % of test clips
  (~42 % of padded errors); results are now reported tuned to the labelled station as well.

## Schedule (updated 27 Dec 09:40)

1. Sunday: q7_m1b_bed, q7_m1b_unl, q7_m1b_unlp (pilots, single changes against q7_m1b).
2. Sunday ~16:15 -> ~22:15: **q7_t256f_scr** — rejected (padded 4.50 vs 3.15 % for q7_t256s, cut 18.0 vs 7.6 %, bench
   -1.18 vs -2.13 dB); (75k steps, architecture only against q7_t256s: same data, no broad
   text; noise beds only if q7_m1b_bed clearly helps). Compared with q7_t256s on the label-tuned test and
   validation recordings (q7_t256s had 250k steps: the screen is at a disadvantage) and on the simulator curve at
   equal steps.
3. ~22:15 -> ~01:15: **q7_t256s_75k**, the matched control (q7_t256s's recipe at 75k steps: the learning rate
   decays over the run's length, so neither q7_t256s at step 75k nor its 250k final is a fair reference).
   ~01:35 -> ~04:35: **q7_t256w_scr**, a single change against the control: band 3 s back and 3 s ahead (q7_t256s
   looks 1 s ahead). Added 19:05 because the screen lags q7_t256s at equal steps (quick bench 12.1 vs 7.2 % at 30k;
   training CTC 0.82 vs 0.77) and bundles four changes (6 layers, ff 1024, 4 heads, full context).
4. Then q7_m1b_rbal (recording-balanced real windows, a pilot), q7_m1b_kd256_unl (online KD from q7_t256s plus KD
   on the unlabeled OK1HRA rows: q7_m1b_unl gave about half of online KD's padded gain on its own), q7_m1b_empty,
   q7_m1b_nb (queue ends ~16:00 Monday).
5. Monday: if t256f beats q7_t256s_75k on real air, its full run (~20 h) and a student distilled from it (online KD,
   plus the unlabeled pool if q7_m1b_unl / unlp help); otherwise d384 or renting is not worth it yet.
6. Renting a GPU only if teacher runs stay above about a day and several variants are needed (synthetic-only
   pretraining; real data stays local).
