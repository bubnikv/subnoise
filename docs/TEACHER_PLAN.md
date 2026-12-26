# Teacher and distillation plan (draft 2026-12-26)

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
| FlexAttention training path | `--flex` | equal arithmetic; +4 % at d64 (+14 % with CUDA graphs), slower at d96 |
| training-step benchmark | scripts/bench_train_step.py | first numbers below; a second, cleaner window on Saturday afternoon |
| downloads | download/ lanes cq_a, cq_b (CQ WW IQ), ord (Dec 18 / Dec 3 / Oct 15-18 ordinary days, 410 GB), labels | running, any time of day (OK1HRA's permission) |

## Teacher

- **Full context, not streaming**: the teacher never runs live, so it sees the whole 12 s window in both directions
  (no attention band, no latency limit). The present d256 streaming teacher (q7_t256s: cw-morse1 cut 8.8 %, padded
  4.5 %, calls 95.5 %; our best real-air model) is the baseline to beat.
- **Size within 6 GB**: d256 x 6 layers (9 M parameters) trains at ~190 samples/s, 2.9 GiB at batch 64 (first
  benchmark); d384 x 8 to be measured (batch 32). 250k steps x 64 samples = 16 M samples: ~23 h at d256 x 6.
- **Data**: simulator with the broad text (share set by the q7_m1b_broad pilot), all impairments, AGC
  augmentation; the cw-morse1 training clips (real, labelled; local only) at 25 %; later real band noise from
  OK1HRA's IQ as the noise bed of synthetic signals (to build).
- **Checks before a long run**: a 75k-step screen of each candidate on cw-morse1 validation and the bench.

## Distillation

- Student: the M1 candidate (q7_m1b's d96 streaming conformer, or what Sunday's jobs pick), trained on simulator
  rows (CTC + KD), labelled real rows (CTC + KD) and unlabeled OK1HRA rows (KD only).
- Teacher cost: an online teacher forward on every batch costs about a third of the teacher's own training step;
  at d256 x 6 that would halve the student's speed. Plan: precompute the teacher's posteriors for the unlabeled
  pool once (401 frames x 42 classes x float16 = 34 KB a window: 300k windows = 10 GB on the HDD) and keep the
  online teacher only for simulator rows, or drop KD there.
- Ceiling: a student reaches its teacher at best; the teacher's errors on real air are inherited, so the teacher
  keeps the real labelled data and the strongest settings (full context, size). Its frame posteriors are the
  target, so no beam search or language model is involved.

## Evaluation (unchanged rules)

cw-morse1 held-out test recordings (cut and padded), the synthetic bench, false text on noise, contest and
ordinary-day replays of OK1HRA IQ (29 Nov held out; new held-out hours from the ordinary-day sets). No station
lists or spot policies in decoder comparisons.

## Schedule (proposal)

1. Sunday: q7_m1b_broad decides the broad-text share; q7_m1b_s2 gives the seed spread; the KD jobs show what
   distillation from the streaming teacher gives.
2. Monday-Tuesday: teacher candidates screened (75k steps each, ~7-9 h at d256 x 6), the best trained in full
   (~1 day); posteriors precomputed for the unlabeled pool.
3. Then the student distilled with the unlabeled pool, against q7_m1b on every evaluation.
4. Renting a GPU only if teacher runs stay above about a day and several variants are needed (synthetic-only
   pretraining; real data stays local).
