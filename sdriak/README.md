# CW decoding material from SDRIAK

Moved here on 2026-12-22 from SDRIAK (github.com/bubnikv/sdriak, branch `codec-study-references`, commit
`553299ed`), so CW decoder work continues in subnoise until there is a well-working decoder. SDRIAK no longer
contains any of it; its history keeps the originals.

The copy is the SDRIAK working tree, with the paths it had there, including edits that were never committed in SDRIAK:
`decoder_modules/cw_engine/KALMAN_EXPLAINER.html` (modified), `decoder_modules/cw_engine/DEEPCW_CPU_PLAN.md` (new),
`doc/research/nn-cw-decoders-denoisers.md` and `doc/research/skimmer-for-linux.md` (modified). The git history of
these files is in SDRIAK: `git log --follow -- decoder_modules/cw_engine` there.

| path | contents |
|------|----------|
| `decoder_modules/cw_engine/` | the CW skimmer engine: a static C++17 library with skimmer-for-linux's semi-Markov Viterbi decoders v2 and v3, the callsign validator and MASTER.SCP dictionary, the polyphase channelizer, the Bell/AG1LE Bayesian decoder (`BELL.md`), the Kalman fading tracker (`FADING_TRACKER.md`), DeepCW neural decoders (`DeepCW.md`, ONNX Runtime), tests, the `cw_bench` benchmark and experiments. `README.md`, `ALGORITHM.md`, `PLAN.md` describe it |
| `doc/research/nn-cw-decoders-denoisers.md` | neural CW decoders and denoisers: e04 DeepCW and HamNoise, VE3NEA DeepCW, AG1LE deepmorse, ggmorse |
| `doc/research/skimmer-for-linux.md` | OK1BR skimmer-for-linux: its v1, v2 and DeepCW engines and their history |
| `doc/todo/cw-engine-cleanup.md` | the cw_engine refactoring backlog |
| `doc/research/forks/cw-decoding-in-forks.md` | the CW-decoding passages of SDRIAK's fork surveys: LDighera's Morse decoder module, the cw_engine port in lzh173/sdriak-zh |

In SDRIAK the library was built with the CMake option `OPT_BUILD_CW_ENGINE` (on by default) and, for DeepCW,
`OPT_BUILD_CW_DEEPCW` (off; ONNX Runtime loaded at run time, models not bundled). No SDRIAK module linked it yet.
Links inside these documents to other SDRIAK files (for example `doc/README.md` or source paths outside
`cw_engine`) point into the SDRIAK repository.

Licence: GPL-3.0, as SDRIAK. Code under `decoder_modules/cw_engine/vendor/` (ONNX Runtime headers) keeps its own licence notices.
