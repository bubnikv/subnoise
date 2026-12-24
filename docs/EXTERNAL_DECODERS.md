# Foreign CW decoders: how they work, how we run them, what we learned

Status 2026-12-24. Scores are in docs/RESULTS.md ("Foreign decoders on the same clips", "False text"). Pins and
file sha256s: `subnoise/eval/external_versions.json`; `scripts/check_external_updates.py` reports upstream changes.

## How they are integrated

- **No third-party code runs.** ONNX graphs run in our process (onnxruntime); PyTorch checkpoints load with
  `torch.load(weights_only=True)` into our re-implementation of the network; every front end and decoding loop
  is ported by reading the pinned source. Downloads live under `/mnt/data/subnoise/models` (not in git), each in
  its own directory; `.pkl` files are never unpickled.
- Each adapter passed a **gate** against its upstream before scoring (identical text, or the project's published
  numbers). Adapter specs for `scripts/eval_offair.py` / `scripts/eval_falsetext.py`:

| spec | decoder | gate |
|---|---|---|
| `deepcw:<onnx>[:native\|tuned][:L,G,S]` | DeepCW v2 engine (model.onnx / model_narrow.onnx), or v1 (meta "log1p": v1's own pipeline) | 40/40 clips = decode_morse.py (v2); 5/5 = v1's decode_morse.py |
| `deepcwapp:<onnx>[:width][:pitch]` | DeepCW web app normal mode (9600 Hz STFT, click/bandwidth shift, streaming segmenter) | 34/40 same text as the engine (expected differences) |
| `cwformer:[dir]` | CWformer field v5 web int8 receiver | held-out "confirmation" set: 46 edits vs 53 published |
| `deepfist::live\|offline` | DeepFist exp27 (tci_decode live loop / eval_real_session offline) | ARRL practice 4.6 % vs README ~7 % |
| `morseformer:[ckpt][:live\|contest\|contest064\|conservative\|raw]` | morseformer v0.6.4 RNN-T (port: `subnoise/eval/morseformer_port.py`) | its bench texts 0.3-1.0 % vs published 0.9-1.7 % |

## CWformer vs DeepCW v2 narrow

| | CWformer (field v5, the int8 ONNX we run) | DeepCW v2 narrow (e04) |
|---|---|---|
| Job | Copies one station from receiver audio; finds and follows the signal in the passband itself | Decodes one channelizer channel; an external channelizer centres each signal, many cheap instances in parallel (a skimmer) |
| Input | Raw mono 8 kHz audio, normalised, blocks of 1,392 samples every 960 (120 ms) | 3 STFT bins (12.5 Hz apart) around the channel's tone, 3,200 Hz, 15 ms hop |
| Front end | In the graph: 12 centred spectra per step with 3 Hann apertures (multi-resolution); level, receiver-band and carrier state carried between steps | Fixed: log1p magnitudes, per-window 90th-percentile normalisation, 8-bit quantised |
| Body | Causal sub-sampling to 50 frames/s (20 ms); 12 causal conformer blocks, d 256, 4 heads, conv kernel 63, rotary positions, attention cache 250 frames (5 s) | 2× stride to 33 frames/s (30 ms); 3 conformer blocks, d 64, 4 heads, FFN 128; bidirectional within the window |
| Size | ~20 M parameters (34 MB int8, 81 MB fp32) | 0.2 M |
| Output | CTC, 65 classes incl. prosigns as single symbols (`<AR> <BT> <KN> <SK> <AS> <HH>`…); an auxiliary spelling head | CTC, 42 classes (letters, digits, a few punctuation, space) |
| Decoding | Streaming greedy CTC, no windows or stitching; trained to hold prefix-ambiguous characters (E/I/S/H/5) until the letter gap; p95 latency 335 ms | Overlapping windows (6-12 s; L/G/S 1/2/3 s), posterior averaging, greedy CTC, 2 s blank-run word-gap rule; latency a few seconds |
| Training | Synthetic curriculum with 1-4 operators in sequence on one channel (biased to similar pitch/speed/key); developed on cw-morse1 references (contamination risk) | Synthetic; data unpublished |
| Real air (cw-morse1 test) | best as cut (4.3 %), no false text on noise; more deletions in long noise and weak signals | 7.9 % as cut, ~10 false characters/hour |

**Compute** (estimate from layer sizes): CWformer ~21 M multiply-adds per 20 ms frame ≈ 1 G per second of audio;
its own measurement int8 single-thread RTF 0.070 (~7 % of a desktop core per stream). DeepCW narrow 0.27 M per
30 ms frame ≈ 9 M/s (18 M with the stitcher); on SDRIAK's fused kernel 0.41 ms per channel-second. Roughly 60× the
arithmetic and ~170× the CPU time. A contest peak of ~2,000 keyed channels: DeepCW narrow ~0.8 core, CWformer on
the order of 140 cores. CWformer suits a single-station receiver or the slow annotator, not the skimmer engine.

## Lessons per decoder

- **CWformer**: the strongest and cleanest (0 false characters/hour); its lead shrinks when clips carry long noise
  (deletions, not insertions). Teacher candidate; check its contamination (cw-morse1 "original" pack) and use
  held-out recordings only.
- **DeepCW v1 / standard / web app**: none beats e04's narrow model on real air (8.5-8.6 % as cut).
- **DeepFist** (CNN + dilated TCN, 3.3 M, GPL): its keying squelch and conditioner (AGC, tone lock, 90 Hz
  filter); live 33 %, offline 14-16 % on the test split; ARRL 4.6 %.
- **morseformer** (conformer + RNN-T, 4.1 M, Apache): fails above its 16-28 WPM training range (ARRL 35/40 WPM:
  68/93 % CER), weakest on real air (20.8 % padded), false text in 95 % of noise segments. Its post-release contest
  preset uses a 100 Hz front-end filter. Not a teacher candidate.
- **morsedesk**: evaluated, not integrated (docs/DECODING_POLICY.md).
