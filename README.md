# subnoise

DNN decoders for HF signals under bad ionospheric conditions — CW first, later RTTY,
denoising and more — with antenna-diversity support, trained on a realistic HF simulator.

- `subnoise/model.py` — narrow conformer CTC decoder, layer-exact replica of
  e04/deepcw-engine `model_narrow.onnx` (verify: `scripts/parity_check.py`).
- `subnoise/features.py` — 3-bin STFT around 800 Hz + `noise_q90_log1p` (identical to deepcw).
- `subnoise/sim/` — simulator: Morse keyer (paddle/bug/straight, jitter, drift, Farnsworth,
  on/off imbalance, edge shapes), Watterson channel (CCIR/ITU presets, Rician, QSB, echoes,
  correlated diversity antennas), QRN/crackle/power-line/radar noise, QRM (CW, carriers,
  SSB, RTTY, FT8), TX chirp/drift/hum, receiver filter/AGC/blanker/clip/ADC.
- `scripts/train.py` — on-the-fly CTC training with a difficulty curriculum.
- `docs/REVIEW.md` — in-depth review of the reference projects; `docs/REFERENCES.md` — pinned source index (`ref/` submodules: `git submodule update --init --depth 1`).

```
~/venv_pytorch/bin/python scripts/train.py --steps 200000 --workers 14
~/venv_pytorch/bin/python scripts/sim_bench.py /tmp/wavs      # listen to scenes
~/venv_pytorch/bin/python -m pytest tests
```
