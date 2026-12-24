# subnoise

DNN decoders for HF signals under bad ionospheric conditions — CW first, later RTTY,
denoising and more — with antenna-diversity support, trained on a realistic HF simulator.

- `subnoise/model.py` — narrow conformer CTC decoder, layer-exact replica of
  e04/deepcw-engine `model_narrow.onnx` (verify: `scripts/parity_check.py`); optional
  training-only auxiliary heads (key state, instantaneous SNR).
- `subnoise/features.py` — 3-bin STFT around 800 Hz + `noise_q90_log1p` (identical to deepcw).
- `subnoise/sim/` — the reference simulator in Python: Morse keyer, Watterson channel (CCIR/ITU
  presets, Rician, QSB, echoes, correlated diversity antennas), QRN/crackle/power-line/radar noise,
  QRM (CW, carriers, SSB, RTTY, FT8), TX faults, receiver; scenes are a clean baseline plus a few
  weighted impairments, SNR500.
- `csim/` — the same simulator in C++ (nanobind module `subnoise._csim`, build with `csim/build.sh`),
  with a threaded batch stream for training (`train.py --sim cpp`, the default).
- `subnoise/eval/`, `scripts/eval_bench.py` — SDRIAK's cw_bench condition grid in Python, decoded with
  e04's stitcher; `scripts/compare_runs.py` compares runs.
- `engine/` — C++ from SDRIAK's CW engine: the narrow model's fused SIMD kernel (AVX2/SSE/NEON),
  channelizer, stitcher, classical decoders as baselines, cw_bench. `hints/sdriak/` — its design notes.
  `engine/kernel/build.sh` builds the kernel alone (`libdcwn.so`); `subnoise/export_blob.py` exports our
  checkpoints to it (with the key-state head), `subnoise/kernel.py` runs it from Python.
- Options beyond DeepCW: `train.py --input-norm running` (causal 3 s input level + a gain channel, track B),
  `--pauses-prob` (long pauses in the training text), `--short-prob` (single short messages with noise
  around them), `--d-model/--ff-dim/--heads/--dropout`; streaming options `--frontend-norm batch --pos-enc rel
  --edge-taper-s --attn-band` with `eval_bench.py --stream` (one pass, no windows; `subnoise/streaming.py`);
  `eval_bench.py --gap-rule silence` (word gaps from the key-state output) and its "short" group (single short
  transmissions in noise, with a strict score that counts false text); `scripts/night_report.py`
  (the morning summary of a night queue). Coherent input: `--input-repr logpolar`, `--coh-bank K`, with
  `--phase-prob` (phase impairments in training); eval groups "phase", "selectivity" and (2 antennas, with
  `--combine ant0|power|oracle`) "diversity", and `--scramble-phase`.
- `scripts/decode_wav.py` — decode a real recording (any WAV) with a checkpoint: candidate pitches, stitched or
  streaming decoding, timestamped text.
- `docs/RESULTS.md` — training results against e04; `docs/HARDWARE.md` — hardware choice for training and skimming; `docs/REVIEW.md` — review of the reference
  projects; `docs/REFERENCES.md` — pinned sources (`ref/` submodules: `git submodule update --init --depth 1`).

```
csim/build.sh                                                     # needs nanobind, libfftw3-dev
~/venv_pytorch/bin/python scripts/train.py --agc-prob 0.7 --out checkpoints/runX
~/venv_pytorch/bin/python -I scripts/eval_bench.py --ckpt checkpoints/runX/best.pt --name runX
~/venv_pytorch/bin/python -m pytest tests
```
