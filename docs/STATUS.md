# Status and next steps (2026-12-24 evening)

Goal (user): improve decoding as much as possible while staying comparable to DeepCW v2 narrow (e04).

## Where we stand

| cw-morse1 test split (real air) | e04 | run8 (ours, d128) | CWformer |
|---|---|---|---|
| CER as cut | 7.9 % | 16.4 % | **4.3 %** |
| CER padded 1 s | 8.9 % | **7.5 %** | 6.5 % |
| CER padded 3 s (every 10th clip) | 8.8 % | **8.2 %** | 8.6 % |
| CER < 10 dB, padded 3 s | 15.3 % | **15.3 %** | 18.7 % |
| false characters / hour, real empty IQ slots | 6 | 37 | 1 |
| exchange-shaped false tokens / hour, noise recordings | 0 | 10.8 | 0 |
| callsigns copied exactly, padded 1 s | **93.3 %** | 92.7 % | 92.0 % |

- Ahead of e04 when noise surrounds the signal and on weak signals; behind on tightly cut clips (first/last
  character; fix under test: run15_edge) and on false text (docs/FALSE_TEXT.md).
- Foreign decoders: docs/EXTERNAL_DECODERS.md. CWformer is the teacher candidate (clean on noise; ~170× DeepCW's
  CPU, so not a skimmer engine). morseformer and DeepFist are far behind on real air.

## Running (local queues; logs in runs/, gitignored)

- Queue 4 (`runs/run13.sh`, `runs/queue4.log`): streaming pieces run13_s4 (done), s3 (done), s2a (running), s2b,
  s1 → `runs/day_report.md`; ends around midnight.
- Queue 5 (`runs/run14.sh`, `runs/queue5.log`), starts after queue 4: run15_edge (`--edge-prob 0.3`) with its
  off-air evaluation (test/validation, as cut and padded → `runs/offair/run15_*`), then coherent runs run14_c1
  (logpolar), run14_c2 (coherent bank 16), refs, run14_c1b, diversity baselines → `runs/night_report2.md`.
- `runs/offair/test_{cut,pad1}_cwnet`: CW-Former v1 (CWformer's synthetic-only predecessor) on the test split,
  int8 and fp32: the contamination check on CWformer.
- OK1HRA downloads (labels lane, evaluation IQ hours at night 22:00-07:00, `/mnt/data/subnoise/download`).

**Found 2026-12-24 evening (docs/FALSE_TEXT.md):** a decode-time **word gate** (drop a word unless one of its
characters is confident) brings our false text to or below e04's: run8 with gate 0.5 costs ~0.4 CER points on real
clips and 0.1 dB on the bench, still better than e04 everywhere; gate 0.7 removes all false text but costs weak
signals. Choice of default pending with the user. `scripts/eval_bench_audio.py` (CWformer on the simulator's
overs, the contamination-free teacher check): **CWformer is ~2.4 dB behind e04 and ~2.9 dB behind run8 in AWGN
and fails in fast fading**; it needs a CW receiver filter (fails on open-band noise). Its cw-morse1 lead does not
transfer; distillation only from confident, agreed windows (docs/EXTERNAL_DECODERS.md).

**Roadmap (2026-12-25):** docs/EVALUATION_AND_ROADMAP.md — the evaluation session (all decoders, all conditions,
compute, heads) and the three target models (M1 IonoSpotter, M2 DX/contest, M3 annotation).

## Next steps (agreed order)

1. **False text** (docs/FALSE_TEXT.md): read the 3.2 h set (target: e04's rate on call/report-shaped strings);
   decode-time gates on spike posterior and SNR head; then training runs, one change each: more noise-only
   windows weighted to our weaknesses (SSB splatter, power line; on top of run12), frame-level no-character loss on
   noise frames, labels without inaudible characters. Minimum-risk fine-tuning only if needed.
1b. **Real-air training** (docs/REAL_DATA_TRAINING.md, proposal for review): cw-morse1's reviewed train clips
   mixed into the simulator stream (then their key-down marks as key-state targets), then sequence-level
   distillation from CWformer on unlabelled cw-morse1 windows (filtered by confidence and agreement).
2. **Morning**: queue 4/5 reports; run15_edge off-air result (does it fix first/last characters?).
3. **Station-change head** (docs/STATION_CHANGE.md): design awaiting the user's review (esp. the ±10 Hz copied /
   ≥ 20 Hz ignored co-channel rule); then exchange scenes in both simulators, the head, spliced real evaluation.
4. **Callsign prior / structure grammar in a CTC beam search** (docs/DECODING_POLICY.md): parked behind 1-3.
5. OK1HRA alignment pipeline (CQ WW eval hours + logs + CW Skimmer + RBN) when the data is complete.

## Open decisions with the user

- Station-change design (above). Not yet approved: the CODEX "now" fixes (diversity oracle phase fix, exporter
  whitelist, scramble seed, strict denominator); the diversity evaluations in queue 5 use the unfixed oracle
  (ITU-poor oracle about 1.5 dB pessimistic).

## Data and handling rules

- Large data under `/mnt/data/subnoise` (index: its README.md; each directory has ABOUT.md). Mixed licences: local
  training/evaluation only, never committed or redistributed.
- Downloads are untrusted: no third-party scripts run; `.pt` only with `weights_only=True`; never unpickle `.pkl`.
- OK1HRA server credentials are never stored in the repository, docs or logs.
