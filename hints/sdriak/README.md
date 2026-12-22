# SDRIAK CW material: ideas and records

Read-only reference: design notes, measurements and research from SDRIAK's CW engine. Nothing here is
built. Where it came from is in [PROVENANCE.md](PROVENANCE.md). The code itself is in [`engine/`](../../engine).

The documents keep their original relative links, written for SDRIAK's layout. Map them like this:

| Path in these documents | Now |
|---|---|
| `decoder_modules/cw_engine/src/…`, `src/…` | `engine/src/…` |
| `decoder_modules/cw_engine/tools/…`, `tools/…` | `engine/tools/…` |
| `experiments/cw_bench/` (cw_bench.cpp, bench.py, compare.py, compare_plot.py) | `engine/experiments/cw_bench/` |
| `experiments/cw_bench/coherent_fading.py` | `hints/sdriak/experiments/cw_bench/coherent_fading.py` |
| `experiments/deepcw_throughput/` | `engine/experiments/deepcw_throughput/` |
| `experiments/*.diff` | `hints/sdriak/experiments/` |
| `figures/deepcw_vs_v3/*.png` | `hints/sdriak/figures/deepcw_vs_v3/` |
| `figures/deepcw_vs_v3/points.csv` | `engine/experiments/cw_bench/baselines/deepcw_vs_v3_points.csv` |
| `doc/research/…`, `doc/todo/…` | `hints/sdriak/doc/…` |
| other SDRIAK paths (`core/`, `doc/README.md`, …) | in github.com/bubnikv/sdriak, not here |

| Document | Use for subnoise |
|---|---|
| `DeepCW.md` | the narrow model in the skimmer pipeline: front end, stitcher, the v3 comparison, the fused kernel's measurements |
| `DEEPCW_CPU_PLAN.md`, `DEEPCW_EXPLAINER.html` | the CPU cost model and the plan for the C engine (its lane-per-window design was not built) |
| `ALGORITHM.md`, `PLAN.md`, `BAYESIAN_DECODING.md`, `BELL.md`, `FADING_TRACKER.md`, `KALMAN_EXPLAINER.html` | the classical decoders (v2/v3 Viterbi, Bell, Kalman fading tracker): ideas and the baseline's design |
| `figures/deepcw_vs_v3/` | e04 narrow (dcw2n) against v3 on the cw_bench grid; the numbers are in `engine/experiments/cw_bench/baselines/` |
| `experiments/*.diff` | proposed v3 changes, never merged |
| `doc/research/`, `doc/todo/` | survey of neural CW decoders, skimmer-for-linux history, cw_engine cleanup backlog |
