# Status and next steps (2026-12-25 afternoon)

Goal (user): improve decoding as much as possible while staying comparable to DeepCW v2 narrow (e04). Three target
models (docs/EVALUATION_AND_ROADMAP.md): **M1** IonoSpotter model (e04's CPU or less, better, stream-ready
posteriors), **M2** DX / contest operator assist, **M3** annotation model (self- / spot-supervised). The full
record of 2026-12-25 is docs/SESSION_2026-12-25.md.

## Where we stand

| cw-morse1 test split (real air, 5,556 clips) | e04 | run16_real (d128) | q7_m1a (d64 window) | **q7_m1b (d96 streaming, one pass)** | CWformer |
|---|---|---|---|---|---|
| CER as cut | 7.9 % | 13.2 % | 12.1 % | 10.2 % | **4.3 %** |
| CER padded 1 s | 8.9 % | 5.6 % | 5.4 % | **4.7 %** | 6.5 % |
| callsign copies (multiset matching), padded | 92.8 % | 93.7 % | 94.3 % | **94.9 %** | 91.7 % |
| CPU (pinned P-core cycles / channel-second) | 2.2-2.5 M | 4.1 M (d128) | 1.4 M | 2.3 M | (large) |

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

## Running (local; logs in runs/, gitignored)

- **Queue 7** (`runs/q7_runner.sh`, jobs `runs/q7_jobs.txt` reread before each job, `runs/queue7.log`): done
  q7_t128s, q7_m1a, q7_m1b; running **q7_t256s** (d256 teacher, 250k, ~Sat 06:00; moved ahead of the call-harvest
  wait at 19:28, the GPU had idled 1.7 h); then q7_m1a_calls (~08:30), q7_m1a_empty, q7_m1a_elem, q7_m1a_kd,
  q7_m1b_kd, q7_tcn, q7_gru, q7_m1b_kd256, q7_m1b_mr (multirate): ends ~Sun 06:30. Sunday's free slots are filled on
  Saturday afternoon from the results (second seed of the best M1 variant, narrow-band d96). Each finished job
  gets its standard evaluations; `runs/ok1hra_watch.sh` scores each on OK1HRA v2.
- `runs/pin_cores.sh`: training on P-cores 0-9, all other jobs on CPUs 10-15 (+18 % training throughput).
- OK1HRA tier-1 call harvest (`scripts/ok1hra_harvest.py` → `/mnt/data/subnoise/derived/ok1hra_calls_{w,r}`),
  A3 faded real shards (`cwm1_train_w12_fade`), second-pass replay (`runs/skimmer/v1_20m_1129_full`), confidence
  ensemble (`runs/ensemble/conf_v1`), replay rescore with plausible / likely-false spots.

## Open decisions for the user (Monday)

1. M1: d64 windowed vs d96 streaming (q7_m1a vs q7_m1b, plus the distilled, call-label and multirate variants);
   so far d96 streaming leads on every real-air measure at e04's CPU.
2. Word gate: 0.6 + 3 s (rule) or 0.5 + 3 s.
3. Sunday GPU slots: second seeds of winners, narrow-band d96 (attention 1 s / 0.25 s), multirate conformer,
   screening runs at 75k steps.
4. Whether to start IonoSpotter integration of the streaming kernel (C greedy decoder with silence rule and gates,
   halved state).

## Next (agent)

Read the running results; multirate conformer code; refine the replay's spot policy and per-station segmentation
(the second pass per detected exchange); tier-2 consensus labels for the harvest; Monday report.
