# Review of reference sources

In-depth review of the 14 projects in `ref/`, pinned to the commits listed in
[REFERENCES.md](REFERENCES.md), plus the NeuroCW blog posts (§9). Written 2026-12-22 for the subnoise goals: DNN decoders
for CW, then RTTY and denoising, with antenna diversity; trained on a realistic HF
simulator; deployed as portable, vectorised C that batches many channels on CPU and GPU.

Claims are marked by how they were established:
**[code]** read in the source, **[measured]** run or computed here,
**[doc]** stated by the authors but not checked.

---

## 1. Summary

1. **One recipe covers CW and RTTY.** e04's DeepCW and DeepRTTY share an architecture:
   a narrow-band magnitude spectrogram at 3200 Hz centred on 800 Hz, a small int8 conv
   frontend, a macaron conformer and a CTC output. Only bins, hop, alphabet and position
   encoding change. One trainer and one inference engine can serve every mode we plan
   to add. **[code]**
2. **Our narrow CW model is a verified replica** of `deepcw-engine/model_narrow.onnx`
   (difference < 1e-4 with the frontend quantisation emulated). **[measured]**
3. **Deployment architecture is an open choice.** e04 uses overlapping 6–12 s windows
   with posterior stitching. ibelinp's vocoders use causal ConvNeXt blocks run one frame
   at a time. The streaming design fits "massively parallel portable C" better: no
   attention, no re-computation of overlapping windows, constant memory per channel.
4. **pathsim has four real bugs** (non-circular fading, broken AWGN, wrong presets,
   unseeded RNG); all four have open PRs. Its core Gaussian-Doppler maths is correct.
   Our simulator avoids all four and has tests for them. **[code] [measured]**
5. **None of the reviewed DNN projects trains on real off-air signals.** Mondrian and
   Escher train on simulated channels and only *evaluate* through real radios over a
   cable. The best evidence for "works on air" in this set is libms110d's practice of
   testing on third-party off-air recordings. We should adopt that. **[doc]**
6. **Free wins for our simulator and training:** a key-down/key-up imbalance and
   real-traffic character statistics (VE3NEA), Blackman-Harris keying edges and contest
   scenarios (MorseRunner), click-vs-crash static (AM simulator), and a theoretical CER
   lower bound (VE3NEA). The first three are already integrated.
7. **The narrow model works on real air (§9.1).** ionospotter runs our exact model in C
   around the clock. Against CW Skimmer Server in CQWW 2026 it reached 87 % recall with
   0.2 % busts, against CW Skimmer Server's 81 % and 3.0 %. That is decoder plus extractor.
   Its AVX2 kernel costs 1.94 ms per 6 s window, which is the CPU baseline for our engine.
   It also documents the model's weak spots: ≥ 45 WPM, flutter, drift, channel edge, slow
   digits and lost word gaps. We now target those in training. **[doc]**
8. **NeuroCW (§9.2)** is a 55 M-parameter conformer with intermediate CTC and a key-state
   auxiliary loss, trained on synthetic data plus real noise beds. Its gains over DeepCW are
   only in-distribution synthetic results. The cheap ideas, the auxiliary heads and real
   noise beds, are worth adopting; the size is not. **[doc]**

---

## 2. e04 projects (DeepCW / DeepRTTY / HamNoise / AM simulator)

### 2.1 deepcw-engine — narrow and wide CW models

**Interface [code]** (`model_narrow.onnx.json`, `examples/python/decode_morse.py`)
- Audio 3200 Hz, Hann 256 (12.5 Hz bins), hop 48 (15 ms). Narrow model input = 3 bins
  (787.5, 800, 812.5 Hz). Wide model input = 65 bins.
- Normalisation `noise_q90_log1p`: the 90th percentile of all magnitudes in the window,
  divided by the Rayleigh factor √(−2 ln 0.1), gives the noise level. Floors are
  peak × 1e-3 and 1e-5. Output = log1p(|X| / noise).
- Output: 42 classes (40 symbols + space + blank) every 30 ms (time stride 2).

**Narrow architecture [code] [measured]** — 199 k parameters
```
[B,1,T,3] → QDQ(uint8) → Conv2d(1→12, 3×3, s=(2,2)) → GroupNorm(6) → ReLU
          → QDQ(uint8) → Conv2d(12→24, 3×3, s=(1,2)) → GroupNorm(8) → ReLU   → [B,24,T/2,1]
          → Linear(24→64) → LayerNorm → + sinusoidal PE
          → 3 × [ ½·FFN(64→128, SiLU) → MHSA(4 heads, seq-first) → ConvModule → ½·FFN → LN ]
          → LayerNorm → Linear(64→42) → LogSoftmax
ConvModule = LN → 1×1 (64→128) → GLU → depthwise k=15 → SiLU → 1×1 (64→64)   (no BatchNorm)
```
Conv weights are per-channel int8; the inputs of both convs are fake-quantised uint8
with fixed scales (0.01364, 0.04050). Without that emulation our float model differs by
up to 3.7 in log-prob on one test case, yet the argmax still agrees ≥ 99.8 %.

**Wide model [code]:** the same structure scaled up to 3.6 M parameters: 3 convs
(32/64/96), d=192, 6 layers, FFN 384, depthwise k=17, 65 bins → Linear(864→192).

**Inference/stitching [code]:** `PosteriorStitcher` runs up to 12 s windows every 1 s
with 4 s of left context, averages log-probs in log space, and weights each window with
smoothstep ramps (2 s left, 1 s right). It dilates non-blank posteriors by ±1 frame,
freezes output 2 s before the window end, and inserts a space after ≥ 134 blank hops
(2 s). Cost: every 30 ms output frame is computed about 8–12 times, so streaming CPU
cost is roughly 10× the model's single-pass cost.

### 2.2 web-deep-cw-decoder — the browser app

- Runs at **9600 Hz, FFT 768, hop 144**, which gives the same 12.5 Hz bins and 15 ms hop
  as 3200/256/48. **[code]**
- **Skimmer / pile-up mode [code]:**
  - Per-bin CW SNR = 90th-percentile power over time ÷ median band power. Pure noise
    scores ≈ 5 dB.
  - Keying sidebands are masked: a bin 18 dB below a neighbour within 150 Hz is dropped.
  - Peaks need a local 25th-percentile floor, SNR ≥ 8 dB, prominence ≥ 4 dB and 50 Hz
    separation.
  - Tracking: up to 5 tracks, lock at 12 dB, release at 9 dB, 400 ms to confirm, 5 s hold.
- The narrow model takes the 3 bins nearest each track: it rounds to the nearest bin and
  does not shift the frequency. Pitch error of up to ±6.25 Hz is therefore part of the
  model's job, so our training mistune is uniform ±6.25 Hz. Tracks run **serially**
  (`for (const track of tracks) await session.run(...)`). Batching them is a free win.
  **[code]**
- **Streaming [code]:** segments of up to 30 s are re-decoded each second, committed at
  word-space split points behind a 1.25 s tail guard, and up to 120 s of audio is kept
  for re-decoding. That is an O(n²) re-decode per segment, fine in a browser but not a
  model for a server.
- The README's "deep-learning noise reduction" in the web app is in fact a 4-pass
  band-pass filter on the pass-through. The DNN denoiser is HamNoise (§2.4). **[code]**
- README benchmark **[doc]**: 0 % CER from 0 to −4 dB SNR in AWGN, < 1.5 % at −8 dB,
  < 8 % at −10 dB (2500 Hz bandwidth, ~50 % duty cycle). It also compares favourably
  with CW Skimmer, fldigi and ggmorse on three YouTube clips.

### 2.3 DeepRTTY

**Interface [code]:** 3200 Hz, FFT 256 with a **96-sample** Hann (window shorter than
the FFT, so finer time resolution), hop 24 (7.5 ms), 25 bins over 650–950 Hz, output
every 15 ms. Alphabet = 32 raw ITA2 codes + blank. LTRS/FIGS shifts and unshift-on-space
are applied after decoding, so the network never has to model shift state.

**Normalisation `noise_q25_active_log1p` [code]:** take a per-frame 25th-percentile
level, drop "silent" frames below 1 % of the 90th percentile of those levels (digital
silence, gaps), then take the global 25th percentile ÷ 0.7585 (the Rayleigh factor for
q = 0.25). This floor stays robust when the signal occupies 2 of the 25 bins.

**Architecture [code]:** the same as the wide CW model (3 int8 convs 32/64/96, d=192,
6 layers, FFN 384, k=17, 3.5 M parameters), with two changes:
- **RoPE** (half-split rotation, applied to q and k in every layer) replaces the
  absolute PE;
- a **LayerNorm after the depthwise conv** (`conv_norm`).

**Streaming merger [code]:** 6 s windows every 4 s, with 0.5 s edge guards. Instead of
averaging posteriors it aligns CTC *spikes* (tokens with position and confidence) across
overlapping windows within 0.45 character. Paired tokens take the more confident
window's symbol; unpaired tokens are kept only by the window that owns that half of the
overlap. Cheaper than DeepCW's stitcher and final once emitted.

**Benchmark [code] [doc]:** fully reproducible. Native fldigi, minimodem and MMTTY cores
are built from pinned sources. Test signals are 30 s, white noise, SNR in 2500 Hz, with
a random start phase within a character.

| CER 10 % | DeepRTTY | fldigi | minimodem | MMTTY |
|---|---|---|---|---|
| macros | −14.4 dB | −7.5 | −6.4 | −6.6 |
| random A–Z | −10.6 dB | −7.4 | −6.4 | −6.5 |

The 3.8 dB gap between macros and random letters is the language model the CTC network
learns implicitly. Our CW evaluation must report random text separately, or this
"language gain" will hide weak demodulation. The model runs at ≈ 290× real time
(`runtime.csv`, realtime factor 0.0034); MMTTY is slower.

### 2.4 HamNoise — DNN denoiser

**[code]** Only the WASM glue (`denoise_web.c`) and the worklet are published. The
network (`mptf_engine.cpp`) and its weights headers are not.
- 9600 Hz, hop 96 (10 ms), 193 bins (FFT 384, 40 ms); the output is **per-bin gains**,
  i.e. a spectral mask.
- Two models (CW, voice), int8 ("q8"), compiled with `-O3 -msimd128 -ffp-contract=fast`.
- Streaming one hop at a time with a fixed algorithmic latency in hops; dry/wet
  cross-fade on model switch; 90 ms default output buffer.

The architecture can't be reviewed. What we can reuse is the interface: a mask on a
193-bin STFT at 10 ms hops, causal, which is the classic RNNoise/DTLN family. A
subnoise denoiser could share our simulator: the target is the clean, faded signal
before noise is added, and the input is the full scene.

### 2.5 web-am-radio-sound-simulator

A perceptual simulator for broadcast AM, not a physical one, but some ideas carry over.
**[code]**
- **Static:** Poisson bursts whose rate is modulated by a slow "activity" process, with
  Pareto(α = 1.6) amplitudes capped at 20×. 8 % are *crashes* (τ = 20–80 ms) and the
  rest *clicks* (τ = 0.3–3 ms). A new burst only replaces a louder decaying one.
  This click/crash split is more realistic than our single family; **adopt**.
- **Fading:** cosine-interpolated value noise, cubic-shaped dB dips ("mostly shallow,
  occasional deep"). A second sky-wave path has a 0.3–1.2 ms wandering delay and a
  Doppler-phase walk. Not Watterson; ignore for training statistics.
- **Receiver:** 4th-order Butterworth IF, AGC (attack/release), diode-detector
  square-law distortion, detector RC, DC blocker, speaker roll-off, hum, saturation.
  Useful for a later AM/SSB voice denoiser, not for CW.

---

## 3. VE3NEA/DeepCW (2021, TensorFlow)

**Model [code]:** Conv2D 32 → MaxPool → Conv2D 64 → MaxPool → Dense 64 → **stateful
LSTM 256** → softmax (CTC). Input: 22 bins × 512 frames, FFT 512 at 6 kHz (11.7 Hz bins),
Kaiser β=6 window of 300 samples, hop 64 (10.7 ms). Streaming via LSTM state; tiny
batches (4).

**Data generator [code]** — the most carefully modelled keying in this set:
- **Text:** character frequencies and word-length distribution from CW Skimmer decodes
  of real traffic (adopted: `skimmer_text`).
- **Timing:** log-normal element lengths with per-style means and deviations for hand
  key, Vibroplex, paddle and computer. For example, a hand-key dash is exp(N(1.5, 0.3))
  dits, a paddle char gap exp(N(1.1, 0.2)).
- **On/off imbalance:** N(0, 0.1) dit added to marks and subtracted from spaces
  (adopted).
- **Signal and noise:** keying × amplitude × fading + complex Gaussian noise → mixed to
  the pitch → real part.
- **Fading:** order-2 Butterworth-filtered complex noise with a cut-off of 1.25 × spread,
  gain 0.946. The PSD is not Gaussian; ours is more faithful.
- **Continuous text:** text runs across batch boundaries. Characters are labelled at
  their end position, and the last batch of a sequence forbids boundary-crossing
  characters. We get the same effect with crop mode.
- **Ranges:** SNR −16…+50 dB, WPM 8–50, Doppler 0.1–3 Hz, pitch error ±30 Hz, noise
  floor ±20 dB.

**Evaluation [code] — worth copying:**
- `error_rate.ipynb` derives the **theoretical minimum CER**. On-off keying in AWGN is
  Rayleigh (key up) against Rice (key down) with an optimal threshold. That bit error
  rate is mapped to CER by treating Morse as a binary code with the measured character
  statistics. A Rayleigh-fading curve is obtained by marginalising over the fade.
  **We should plot our CER against this bound.**
- `accuracy_charts.ipynb` compares DeepCW with **CW Skimmer on the same synthetic data**
  over WPM 8–48, Doppler 0.1–3 Hz and SNR −16…50.
  - DeepCW, paddle, 24 WPM, 0.1 Hz: CER 95 / 82 / 47 / 32 / 20 / 8.5 / 5.6 / 2.5 / 2.0 %
    at −16 / −12 / −6 / −3 / 0 / 6 / 10 / 20 / 50 dB (3 kHz key-down SNR).
  - These are far worse than e04's numbers, partly because of the SNR convention and
    partly the older model.

---

## 4. VE3NEA/MorseRunner (Delphi, MPL-2.0)

**Signal chain [code]:** each station renders a keying envelope at 11025 Hz.
- **QSB:** gain = |3-pass moving average of complex uniform noise|, applied per quarter
  block with linear interpolation. Bandwidth 0.1–0.6 Hz; 30 % of stations get "flutter"
  at 3–33 Hz. This is *amplitude only*: no phase or Doppler spread, so the carrier stays
  coherent. That is wrong for a narrow-band decoder that sees phase-driven bin leakage.
- **Mixing:** all stations are mixed at complex baseband with per-station BFO
  (pitch ~ N(0, 300 Hz), clipped) and RIT.
- **Noise:** complex *uniform* noise (Gaussian after the filter by the central limit
  theorem).
- **QRN:** 1 % of samples at 60× noise, plus spawned burst stations of random length
  with 1 % impulse density and amplitude 1e5·10^(2u).
- **QRM:** a spawned station sending long CQs, QRL? or QSY at 30–50 WPM, with
  1–5 repeats.
- **Receiver:** a 3-pass moving-average filter (≈ Gaussian, 0.7·fs/BW points) and an AGC
  with 5 ms attack/hold.
- **Keying:** `TKeyer` makes *perfect* computer timing with Blackman-Harris-integrated
  edges (5 ms). There is no hand-keying model at all, so MorseRunner is a source of
  scenarios, not of operator timing.
- **Operators [code]:** WPM = your speed × U(0.5, 1); patience, reply timeouts and send
  delays drive the exchange. LIDs send wrong RSTs (3 %) or wrong numbers (10 %). Each
  station has a skill level 1–3.

**Use for subnoise:** port the pile-up dynamics: N callers within ±300 Hz, starting at
random times, different WPM, repeating calls, partial calls ("DL1?"), and exchanges.
`contest_text` covers the text. A full event-driven pile-up generator (who transmits
when) is the next step. Callsigns: `Master.dta` (Super Check Partial) is not in the repo.

---

## 5. bubnikv/pathsim — verification

PathSim (AE4JY, 2000) ported to a command-line C++ tool. Watterson model with up to
3 paths at 8 kHz.

### Correct **[code] [measured]**
- **Doppler filter:** `GaussFIR::init` uses σ_t = Fs·√2 / (2π·F2sig). The filter's
  amplitude response is √(target PSD), so the realised 2σ power spread equals the
  requested one (PR #4 documents this; Mondrian-era reimplementations that dropped the √2
  realised 0.71× the spread).
- **Unit power:** the coefficients include the 1/(√(2π)·σ) prefactor and the gain is
  √(rate / (4·spread·0.62666)). Computed here, the output power is **1.000** for every
  (rate, spread) pair from (12.8, 0.1) to (320, 30).
- **Multi-rate generation** at 12.8 / 64 / 320 Hz followed by ×5 polyphase interpolation
  stages up to 8 kHz is sound and cheap.

### Bugs **[code]**, all with open PRs by spinkham

| # | Bug | Effect |
|---|---|---|
| PR 3 | `Hilbert::filter_block` stores `(x, x)` and multiplies by the I taps only; `QKptr` is computed but unused | The "analytic" signal is a 45°-rotated real signal, so fading is **non-circular**: Hoyt-like envelope, mean/rms 0.78 instead of 0.886, about 2× the deep-fade probability |
| PR 6 | `pInOut[i] = g*pInOut[i++] + acc` | Undefined/shifted under C++17 sequencing; any AWGN run outputs uncorrelated noise (corr ≈ 0). Also a missing `<cstring>` breaks GCC 13 builds |
| PR 5 | Preset table | `ccir-poor` 0.5 Hz (should be 1.0); `midlat-quiet` 0.5 Hz (0.1); `midlat-moderate` collapsed to one path with a spurious 0.5 Hz offset (should be 2 paths, 1 ms, 0.5 Hz) |
| PR 7 | `rand()` never seeded | Every run is bit-identical; ensemble statistics silently become one realisation |

### Other limitations **[code]**
- `OFFSET_FREQ_CONST = 2π/8000`: Doppler shift assumes fs = 8 kHz.
- Spread is clamped to [0.1, 30] Hz, and below 0.1 Hz fading is switched off entirely.
- SNR is set from a running signal RMS (an IIR over blocks). With keyed CW the signal
  RMS swings with the duty cycle, so the noise level pumps.
- Noise is band-limited to a 3 kHz Hilbert band and SNR is referenced to it.
- Delays are rounded to 0.125 ms.

**Action:** adopted the preset table with the PR 5 corrections. Our generator
(FFT-shaped Gaussian PSD, analytic normalisation) has tests for circularity, Rayleigh
envelope, spread (autocorrelation), unit power, presets and diversity correlation
(`tests/test_channel.py`). If you maintain pathsim, merging PRs 3, 5, 6 and 7 makes it
correct.

---

## 6. ibelinp projects

### 6.1 Mondrian (HF, SSB) and Escher (VHF/UHF, FM) neural vocoders

**What they are [doc]:** end-to-end neural voice. An encoder maps speech to 44 analogue
values per 30 ms, which are sent as OFDM (Mondrian: 47 carriers at 50 Hz, 350–2650 Hz,
PAPR 3.2 dB) or as constant-envelope phase modulation (Escher). A decoder rebuilds
16 kHz speech. Encoder and decoder were **trained jointly through a simulated channel**.
Training code is not published. Evaluation: PESQ against FreeDV RADE V1/V2 and analogue;
Escher was additionally tested with a signal generator → 30 dB attenuator → IC-R8600
over cable, where simulation and cable agree within 1 dB.

**Inference engine [code]** — the most relevant part for us:
- Plain C99 with no dependencies, `-O3 -ffast-math`.
- `dot()` uses GCC `vector_size(16)` types with **8 independent accumulators** to hide FMA
  latency, plus a scalar fallback. One source compiles to SSE/AVX on x86 and NEON on ARM.
- `matvecs()` (Escher) applies one weight row to *n* frames at once, reusing weights
  across the batch. This is the same trick we need for batching many CW channels.
- **Causal ConvNeXt block:** a ring buffer of the last 7 frames → depthwise conv → LN →
  Linear(d → mult·d) → GELU (erf) → Linear → layer-scale γ → residual. Strided convs
  (×3) downsample frames; transposed/up-projections upsample.
- **Weights:** int8 with one fp32 scale per row, **dequantised to fp32 at load**. int8
  only shrinks the file (15–17 MB); compute stays fp32 SIMD. A true int8 GEMM
  (VNNI/SDOT) would be the next speed step.
- Performance **[doc]:** Mondrian is about 8 % of one Apple M5 core for TX + RX
  (11 M + 4 M parameters); Escher RX runs at 11× real time per core.

**Receivers [code]:** pilot-chirp acquisition (alternating chirps separate frequency
from timing error), a multi-window lock search (0.24 / 0.48 / 0.96 s), per-carrier
channel-state information fed to the decoder, and a noise blanker that marks short
bursts and bridges them with straight lines.

**Channel simulators [code]:**
- Mondrian `chansim.c`: 2-path, path gains from two cascaded one-pole low-passes at
  0.6 × Doppler (approximately Gaussian, with heavier tails), 63-tap Hamming Hilbert,
  windowed-sinc receive filter, xorshift RNG, a 60000-step warm-up.
- Escher `radiosim.c`, impairments worth copying:
  - ignition noise (50 pulses/s, 30 dB over 1 ms of noise);
  - power-line noise (1 ms of +20 dB noise, 120 times a second);
  - "hills" (slow 6 dB-rms level changes);
  - "gaps" (200 ms dropouts every second);
  - mobile Rayleigh fading up to 120 Hz.

### 6.2 libms110d — MIL-STD-188-110D modem (no DNN)

A clean-room PSK serial-tone modem in C99. There is **no neural network**; "training" in
the source means equaliser training/probe symbols. **[code]**
- **Channel sim (`tests/chansim.c`) [code]:** Gaussian Doppler PSD with σ_f = BW/2 and
  σ_t = 1/(2π√2·σ_f), FIR truncated at ±4σ, generated at max(200 Hz, 40 × spread) and
  linearly interpolated, SplitMix64 RNG. The maths matches ours. It normalises each
  realisation to unit power; its own comment warns that this is a convenience, because
  power is an ensemble property. Ours normalises analytically, so deep-fade windows
  survive.
- **Evidence ladder [doc], the key lesson:** every correctness claim states its rung:
  1. self-consistency;
  2. published check values;
  3. on-air observables;
  4. third-party off-air recordings (sigidwiki corpus, mode-labelled, "no shared
     ancestry");
  5. the standard's performance table (Table XVI) as the release gate.
  It also uses *oracle* tests (a perfect channel estimate) to find which half of the
  receiver is the bottleneck, and marks second-hand LLM-relayed claims as unverified.
- **Watterson validity [doc]:** the model is valid for 3 kHz narrow-band signals; it
  becomes inaccurate only when the symbol interval approaches the delay spread
  (ITU's largest test spread is 7 ms). Fine for CW and RTTY.

### 6.3 Demo repositories
`escher-vocoder-demo` and `mondrian-vocoder-demo` are GitHub Pages sites with audio
samples, videos and the Mac app. They have no licence file and no code of interest;
they are kept only for the audio examples.

---

## 7. Cross-cutting comparison

### 7.1 Fading generators

| Project | PSD shape | Normalisation | Circular | Notes |
|---|---|---|---|---|
| **subnoise** | exact Gaussian (FFT) | analytic E\|z\|² = 1 | yes (tested) | Rician, QSB, echoes, diversity ρ |
| pathsim | Gaussian FIR | analytic | **no** (Hilbert bug) | preset and AWGN bugs, unseeded |
| libms110d | Gaussian FIR ±4σ | per realisation | yes | clean reference |
| Mondrian | 2 × one-pole | analytic | yes | approximation |
| VE3NEA DeepCW | Butterworth-2 at 1.25 × spread | per block | yes | crude |
| MorseRunner | 3 × moving average | — | amplitude only | QSB/flutter only |
| AM simulator | value noise | — | — | perceptual |

### 7.2 Noise and interference models

| Effect | subnoise | Elsewhere worth borrowing |
|---|---|---|
| Lightning static | Poisson clusters, Pareto amplitudes | AM sim click/crash split with activity modulation |
| Impulsive background | Bernoulli-Gaussian | MorseRunner 1 % @ 60× |
| Ignition | — | Escher: 50 pulses/s, +30 dB |
| Power line | 2× mains impulses | Escher: 1 ms of +20 dB at 120 Hz |
| Dropouts / level hills | QSB | Escher gaps (200 ms/s), hills (6 dB rms) |
| QRM CW | random stations | MorseRunner pile-up dynamics |
| Receiver AGC | peak AGC, attack/decay/hang | MorseRunner 5 ms; AM sim diode detector |

### 7.3 Inference and streaming strategies

| Project | Strategy | Cost per output frame | Latency |
|---|---|---|---|
| deepcw-engine | 12 s windows every 1 s, log-prob stitching | ~10 × forward | ~2 s + window |
| DeepRTTY | 6 s windows every 4 s, CTC-spike alignment | ~1.5 × forward | ~2–4 s |
| web DeepCW | growing 30 s segments re-decoded each second | O(n²) | ~1.25 s |
| ionospotter v4 | e04 stitcher at L1/G2/S3: 6 s windows every 3 s | ~2 × forward | ~3–5 s |
| VE3NEA DeepCW | stateful LSTM | 1 × | 1 frame + lookahead |
| Mondrian/Escher | causal ConvNeXt, frame by frame | 1 × | model delay (120 ms) |

### 7.4 Training-data philosophy

Everyone trains on synthetic data; nobody here trains on off-air recordings. The
differences lie in how well the synthesis is checked:
- e04: undisclosed generator, strong external benchmark.
- VE3NEA: statistics measured from real traffic and a theoretical bound.
- libms110d: an evidence ladder ending in real recordings and a standard's table.

---

## 8. Recommendations for subnoise

**Simulator**
1. Add an AM-sim-style click/crash static split, Escher's ignition noise and dropouts
   ("gaps"), and a MorseRunner-style event-driven pile-up generator (callers that start,
   repeat and stop).
2. Fetch Super Check Partial callsigns (with your OK) for realistic calls.
3. Keep VE3NEA's per-style log-normal timing table as a second keyer model, and sample
   between ours and theirs.

**Evaluation** (adopt an evidence ladder like libms110d's)
4. Rung 1 (now): a fixed synthetic test grid of WPM × keyer × channel preset × SNR,
   with **random text and language text reported separately** (DeepRTTY showed a
   3.8 dB language gain).
5. Rung 2: plot CER against VE3NEA's theoretical OOK bound (AWGN and Rayleigh).
6. Rung 3: run the reference models (deepcw-engine narrow and wide, DeepRTTY) on the same
   grid with their own stitchers, as baselines.
7. Rung 4: a corpus of real off-air recordings with transcripts (WebSDR/KiwiSDR captures,
   contest audio, YouTube clips like e04's), with no shared ancestry with the simulator.

**Architecture and deployment**
8. Train two variants on the same data:
   - (a) the exact deepcw narrow conformer (done);
   - (b) a **causal streaming** model: ConvNeXt blocks, or a conformer with chunked
     causal attention, run frame by frame.
   Compare CER at equal compute. (b) removes window re-computation (~10× cheaper per
   stream) and maps onto Mondrian-style portable C.
9. Engine design, borrowed from Mondrian/Escher:
   - one C99 source using vector extensions with 8 accumulators;
   - batch-major `matvecs` so one weight read serves N channels;
   - int8 weights, with true int8 dot products (VNNI/SDOT/i8mm) as a later step;
   - one shared wide STFT (or Goertzel bank) feeding all tracks.
   GPU: the same model, exported as ONNX or TensorRT with dynamic batch = channels.
10. **Diversity:** stack antennas as input channels (the model already accepts
    `in_channels`) and also try late fusion (average per-antenna log-probs). The
    simulator already produces partially correlated fading and partly shared QRN.

**Next modes**
11. RTTY: reuse the trainer with DeepRTTY's interface (25 bins, 96-sample window,
    7.5 ms hop, ITA2 alphabet, RoPE, conv_norm) and their benchmark harness for
    comparison with fldigi, minimodem and MMTTY.
12. Denoiser: a causal mask network on a 193-bin STFT at 10 ms (HamNoise interface),
    trained on our scenes with the clean faded signal as the target.

---

## 9. Sources added on 2026-12-22

### 9.1 ok1hra/ionospotter — a production skimmer on the narrow model

`ref/ionospotter` at `02a84f8` (GPL-3.0). It is a Linux, C/GLib, multi-band CW/RTTY/digital
skimmer fed by a Red Pitaya (Dan OK1HRA's fork of Richard OK1BR's skimmer). Its default CW
engine, "v4.1 DeepCW", runs **the same `model_narrow.onnx` as our replica** (sha256
`fc80c4ba…46e5`, identical to `ref/deepcw-engine`) through a hand-written C forward pass. It is
the only project in this set that runs a DeepCW model around the clock on real air and
measures it against CW Skimmer Server. The engine documentation (`docs/DEEPCW.md`,
`docs/DEEPCW-V4.md`, `docs/EXTRACTOR.md`, `docs/PHASING.md`) is a log of measured decisions,
including rejected ones.

**Inference engine** **[code] [doc]**
- `src/engine/dcw4_kernel.c` and `conformer.inc` hold the narrow network in C. It is a port
  of SDRIAK's C++ kernel (bubnikv/sdriak `850a08d`, your project). Weights are converted
  from the ONNX file into an aligned blob by `tools/deepcw_narrow_extract.py`, with a NumPy
  check against onnxruntime.
- AVX2+FMA, SSE2 and generic encoders are picked at run time. All three are bit-identical to
  SDRIAK's C++ (622,440 log-probs, none differ). They agree with onnxruntime to |Δp| ≤ 1e-4.
- The frontend's uint8 QDQ is reproduced exactly. It is built with `-ffp-contract=off`,
  because one rounding difference before the quantiser moves a feature by a whole 0.04 step.
  This is the same effect that cost us up to 3.7 in log-prob before we emulated QDQ.
- The im2col convolutions are padded to 16 lanes, and the 42 classes to 48.
- **Cost on an i5-1135G7** (6 s window = 375 frames):

  | Encoder | ms per window | Keyed channels per thread, one window every 3 s |
  |---|---|---|
  | AVX2 | 1.94 | ~1,550 |
  | SSE | 5.19 | ~580 |
  | generic | 15.5 | ~190 |

  The AVX2 figure is 0.63 ms of CPU per keyed channel-second. The network is ~97 % of a
  channel's cost. Idle channels run no inference: a keyed-line energy gate decides.
- **This is the CPU baseline our C engine must beat.** It is per-window, fp32, without int8
  dot products, and without batching across channels.
- The old "DeepCW v1" path ran the wide model through onnxruntime, with an optional CUDA
  execution provider. It batched up to 32 windows per run (80 m replay: 2.9× real time on
  CUDA against 1.6× on CPU).

**Streaming and stitching** **[code] [doc]**
- `dcw4_stitch.c` ports e04's `PosteriorStitcher`, run at L 1 s / G 2 s / S 3 s: 6 s windows
  every 3 s, about 2× re-computation. Our §7.3 figure of ~10× is for e04's default of 12 s
  windows every 1 s. The overlap is a tunable, not a property of the model.
- A practical fix: frames no window covered are stored as a gap, not as zero rows. Upstream's
  zero row per frame grew to ~10–25 GB after hours of quiet channels.
- **Words, confidences and calls.** Committed characters leave as whole words, with the mean
  posterior as confidence. A call reader scores each word against MASTER.SCP calls within
  two edits by the CTC forward sum. A dictionary call that wins by 2 nats replaces the
  reading. It also re-joins calls torn before a digit.
- The **evidence extractor** (`callev.c`) groups words into tracks and voices using each
  word's own frequency offset (< 1 Hz) and level. It sums free-ends CTC keyword scores over
  repeats and decides runner versus caller from CQ/TU/5NN evidence.

**Measured behaviour of the narrow model** (SDRIAK's and ionospotter's benches) **[doc]**
- Against their classical decoder (v3):
  - AWGN 10–40 WPM: 2.5–5 dB more sensitive at 10 % CER;
  - fading up to 1 Hz spread: 7–14 dB better;
  - impulse noise: far ahead;
  - no false text in 20 h of noise.
- **Worse:**
  - 45 WPM;
  - 10–30 Hz flutter;
  - 2 Hz/s drift;
  - a tone at a channel's edge;
  - spurious spaces before digits at ≤ 12 WPM, which tear calls ("OK2B TK").
- **Word gaps are lost** after long pauses and at the start of an over. CQ runs glue together
  ("CQCQCQDE", "DEOK1FHI").
- **The last ~0.4 s of a window is unreliable.** Readings there are 11–44 % right, 71 % at
  384–512 ms from the end, and 85–92 % further in. The bidirectional model needs about 0.5 s
  of right context.
- Two tones 100 Hz apart in one wide-model window produce plausible nonsense. The 3-bin
  narrow input limits this, but our near-QRM scenes are where it would show.
- The wide model's InstanceNorm epsilon silenced weak but clean real IQ until each window was
  peak-normalised. Our narrow pipeline's q90 noise normalisation avoids it.

**Real-air evaluation** **[doc]**
- Method: `skimmer-compare` runs the live skimmer and CW Skimmer Server on the same antenna,
  with RBN as the referee and per-episode analysis.
- CQWW 2026, 159.6 band-hours, all bands:

  | | Recall | Held | Bust |
  |---|---|---|---|
  | v4 + balanced extractor | 86.8–87.4 % | 1.2–1.6 % | 0.2–0.3 % |
  | CW Skimmer Server | 80.5–81.1 % | 1.1 % | 3.0 % |

- Off a contest: 79.4–79.9 % recall against CW Skimmer Server's 74.1–76.3 %.
- These are system numbers: decoder plus extractor plus MASTER.SCP. They show the narrow model
  holding up on real air. Much of the margin comes from the CTC posteriors being used
  downstream, not from greedy text.
- **A cautionary result** (`docs/WEAK-SIGNAL.md`): a classical weak-signal path that won
  clearly on their synthetic sweep did worse live and was reverted. "The synthetic bench did
  not predict live air."

**Synthetic truth: `tools/pileup-sim/`** (credited as "Vojta OK1IAK's method") **[code]**
- Chain: a MorseRunner-like scene generator → each station's keying at 8 kHz → **pathsim per
  station**, with its own preset and seed → mix at RF with SNR in 500 Hz → v4 → extractor →
  a verdict against the exact truth (ok / held / bust / recall, McNemar between variants).
  Dev and test sets use disjoint seeds and halves of MASTER.SCP, and a spent test set is
  never reused. It also has an RTTY mode.
- **Realism check:** the share of clean words (an SCP call, CQ, TEST, 5NN, TU) by SNR is
  compared between real CQWW dumps and the synthetic presets. Real 26/44/49/61 % at
  0/10/20/30 dB lies between `ccir-good` and `ccir-moderate`. We can adopt this metric to
  calibrate our simulator's preset mix against real decodes without transcripts.
- **Problem found here:** `pathsim-seed.patch` adds only `--seed` and the missing includes. The
  pinned pathsim `b5fa9ae` still has:
  - PR 3: non-circular, Hoyt-like fading, about 2× the deep-fade probability;
  - PR 5: `midlat-quiet` at 0.5 Hz instead of 0.1 Hz, `ccir-poor` at 0.5 Hz, and
    `midlat-moderate` collapsed to one path.

  Their realism table's `midlat-quiet` row is therefore really a 0.5 Hz channel. PR 6 (AWGN)
  does not bite, because they add noise in the mixer. Merging PRs 3 and 5 into pathsim, or
  having pileup-sim use our generator, would correct their benches.

**Two antennas, phased** (`docs/PHASING.md`) **[doc]**
- `combiner.c` applies per-channel weights (A, B, MRC, MVDR, a fixed weight, or Auto). Layer 2
  steers each channel's weights from the CW decoder's mark probability (`mark_prob`). The gain
  is measured on key-down and key-up samples. The weights compete, each judged on the samples
  that follow it.
- **Measured over the better antenna:**

  | Data | Transmissions | Median gain |
  |---|---|---|
  | Recorded pairs | 648 | +0.67 dB |
  | Live 10/15 m | 28,770 | +0.28 dB |

  For comparison:
  - a fixed MRC weight known in advance gives +0.72 dB;
  - their bound for two antennas with independent noise is +3 dB;
  - with a common interferer to null, single measurements reached tens of dB (+15.7 dB on
    one band). PHASING.md "Combining and cancelling" explains these as cancellation, not
    combining gain.
- **For our diversity goal:**
  - median combining gains on real antennas are small. A diversity DNN has to beat MRC/MVDR
    driven by a decoder's marks, not just a single antenna.
  - their recorded A/B IQ pairs, `*.cf32` in `[record]` (not in git), would be the real
    two-antenna test data we lack.

**Licence.** GPL-3.0-or-later. The kernel and stitcher derive from SDRIAK (yours, GPL) and
e04 (MIT). We treat it as reference material, like the other GPL sources.

### 9.2 NeuroCW (KD8CEC) — a large conformer trained on synthetic data

Blog posts, not a repository: [Part 1](https://www.hamskey.com/2026/10/neurocw-part-1-deep-learning-cw-decoder.html)
(2026-10-31) and [Part 2](https://www.hamskey.com/2026/11/neurocw-part-2-call-for-real-on-air-cw.html)
(2026-11-02), by Ian Lee KD8CEC. Read 2026-12-22. Most figures are images, and their numbers
were not readable. No code, no weights and no licence are published.

**Model** **[doc]**
- Audio in, text out: a Conformer with CTC for English, Korean (Hangul) and Japanese (Wabun),
  with a 144-token vocabulary.
- Input: a "5 ms STFT" over 156–1406 Hz (about 1.25 kHz wide, against our 37.5 Hz).
- "Large": d = 384, 16 layers, 6 heads, **55.3 M parameters**, about 280× our 199 k.
- Greedy CTC. RoFormer (RoPE) is cited.
- **Two auxiliary losses:** intermediate CTC (Lee & Watanabe 2021) and a **key-up/key-down
  detector** head.

**Training** **[doc]**
- On-the-fly synthetic data with nothing stored on disk. Text, keying and channel are
  randomised, with three key types (jitter, weight, rise time). The HF channel simulator has
  QSB and QRM; its parameters are not given.
- **Noise beds from five real band recordings** (20 m, 40 m, the CW band), "cleaned of
  embedded CW".
- **SNR curriculum:** the lower limit slides from +5 dB to −20 dB over the first 25 % of
  training. The SNR definition is not stated.
- Hardware: about 128 GPU-hours over 10 chained runs on a DGX Spark.

**Results** (all synthetic, from the same simulator family; the author says so) **[doc]**

| Test | NeuroCW | DeepCW |
|---|---|---|
| Benchmark, 450 clips, AWGN, all SNRs | 5.07 % CER | 18.33 % |
| Benchmark at −12 dB | 10.18 % | 52.24 % |
| "Realistic channel", English | 8.42 % | 26.80 % |

- The post does not say which DeepCW was the baseline (web app, wide or narrow).
- Text claim: ≤ 0.35 % CER down to −8 dB.
- **Heavy keying weight** (0.55) was missed until two real recordings exposed it. A targeted
  fine-tune then cut its synthetic error from 13.4 % to 0.1 %.
- Real-air CER: "not measured yet". Part 2 is a call for real recordings with 100 % verified
  transcripts, to be released as an open benchmark. Format: native WAV/FLAC, the sender's
  mistakes kept, prosigns as `<AR>`.

**Assessment**
- It confirms the recipe we use: synthetic on-the-fly data, a conformer, CTC and an SNR
  curriculum.
- It gives no evidence for its size. The comparison is synthetic, in-distribution, and
  against an unidentified DeepCW. A 55 M model with a 1.25 kHz input is the opposite of our
  "massively parallel CPU" goal: roughly 300× the narrow model's compute per channel.
- Ideas worth taking:
  1. **A key-state auxiliary head.** Our simulator already produces the gate signal
     (`Keying.gate`). A 1×1 head on the encoder with BCE costs nothing at inference, and it
     also gives phasing the `mark_prob` signal ionospotter uses.
  2. **Intermediate CTC** on layer 2 of 3. It is a cheap regulariser.
  3. **Real noise beds** mixed with synthetic noise. We could record band noise ourselves or
     cut it from KiwiSDR captures between overs.
  4. **A curriculum on the SNR floor**, rather than only on our general difficulty knob.
  5. **Their future open real-air benchmark**, as rung 4 of our evidence ladder, once released.

### 9.3 What changes for subnoise

13. **Baseline numbers for the C engine.** Match or beat 1.94 ms per 6 s window per AVX2
    thread (0.63 ms per keyed channel-second) for the narrow model. Batching across channels
    and int8 dot products are where we can win. Use ionospotter's exactness approach:
    a per-ISA bit-exactness gate, and `-ffp-contract=off` around the QDQ frontend.
14. **Extend the simulator to the narrow model's measured weak spots**, and report each as its
    own test-grid axis:
    - up to 50 WPM (ours stops at 40);
    - 10–30 Hz flutter (we have `ccir_flutter` at 10 Hz and `auroral_buzz`);
    - drift up to 2 Hz/s (ours is about 0.5 Hz/s);
    - mistune to the channel edge;
    - ≤ 12 WPM digit spacing;
    - heavy keying weight (we have ±0.35 imbalance);
    - CQ runs with short word gaps, and long pauses between overs. Make sure our labels keep
      those spaces.
15. **Train the key-state auxiliary head and intermediate CTC** on the narrow architecture.
    The ONNX export drops the extra heads, so the deployment model stays identical.
16. **Streaming lookahead.** About 0.5 s of right context is what the bidirectional model's
    tail tells us. A causal or chunked model (recommendation 8b) should get about 0.5 s of
    lookahead, not zero.
17. **Realism metric without transcripts.** Compare the clean-word share by SNR between our
    scenes decoded by the reference model and ionospotter-style real decodes.
18. **Diversity target.** Beat MRC/MVDR driven by decoder marks, which gives +0.3 to +0.7 dB
    median on real antennas, not just a single antenna. Ask OK1HRA for recorded A/B pairs as
    test data.
19. **pathsim.** Merging PRs 3 and 5 fixes ionospotter's pileup-sim as well.
