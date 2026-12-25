# Status and next steps (2026-12-25 afternoon)

Goal (user): improve decoding as much as possible while staying comparable to DeepCW v2 narrow (e04). Three target
models (docs/EVALUATION_AND_ROADMAP.md): **M1** IonoSpotter model (e04's CPU or less, better, stream-ready
posteriors), **M2** DX / contest operator assist, **M3** annotation model (self- / spot-supervised). The full
record of 2026-12-25 is docs/SESSION_2026-12-25.md.

## Where we stand

| cw-morse1 test split (real air, 5,556 clips) | e04 | run8 (d128) | **run16_real** (run8 + real clips) | CWformer |
|---|---|---|---|---|
| CER as cut | 7.9 % | 16.4 % | 13.2 % | **4.3 %** |
| CER padded 1 s | 8.9 % | 7.5 % | **5.6 %** | 6.5 % |
| callsign copies (multiset matching), padded | 92.8 % | 92.4 % | 93.7 % | 91.7 % |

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
  q7_t128s, q7_m1a; running **q7_m1b** (d96 streaming, real data, ~18:00); then wait for the call harvest →
  **q7_m1a_calls** (OK1HRA call labels, partial CTC), **q7_t256s** (d256 teacher, 250k, ~12-18 h), q7_m1a_empty,
  q7_m1a_elem, q7_m1a_kd, q7_m1b_kd, q7_tcn, q7_gru, q7_m1b_kd256: ends around Sunday morning. Each finished job gets
  its standard evaluations; `runs/ok1hra_watch.sh` scores each on OK1HRA v2.
- `runs/pin_cores.sh`: training on P-cores 0-9, all other jobs on CPUs 10-15 (+18 % training throughput).
- OK1HRA tier-1 call harvest (`scripts/ok1hra_harvest.py` → `/mnt/data/subnoise/derived/ok1hra_calls_{w,r}`),
  A3 faded real shards (`cwm1_train_w12_fade`), second-pass replay (`runs/skimmer/v1_20m_1129_full`), confidence
  ensemble (`runs/ensemble/conf_v1`), replay rescore with plausible / likely-false spots.

## Open decisions for the user (Monday)

1. M1: d64 windowed vs d96 streaming (q7_m1a vs q7_m1b, plus the distilled and call-label variants).
2. Word gate: 0.6 + 3 s (rule) or 0.5 + 3 s.
3. Sunday GPU slots: second seeds of winners, narrow-band d96 (attention 1 s / 0.25 s), multirate conformer,
   screening runs at 75k steps.
4. Whether to start IonoSpotter integration of the streaming kernel (C greedy decoder with silence rule and gates,
   halved state).

## Next (agent)

Read the running results; multirate conformer code; refine the replay's spot policy and per-station segmentation
(the second pass per detected exchange); tier-2 consensus labels for the harvest; Monday report.
