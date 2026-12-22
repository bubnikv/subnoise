# skimmer-for-linux (OK1BR) — CW decoder architecture and prior art

*Researched 2026-10-03; §3 walkthrough, §3a forum record / SDC / hints for v2, and §5 origin timeline added 2026-10-06. Sources: the repository at commit `12154fc` (local clone `D:\src\skimmer-for-linux`), its git history, AG1LE's `morse-wip` source (Bell 1977 port), the fldigi and RSCW sources/docs, the author's public posts on X and LinkedIn, and the literature cited at the end. The Bell thesis and the 1977 Maryland report PDFs on DTIC returned HTTP 403 and were not read directly; both are mirrored on the Internet Archive (see §7) and have not been digested yet.*

## Scope

What CW decoders skimmer-for-linux ships, how each works, which models it uses and how CPU vs. CUDA is handled; a deep dive into the default classical decoder ("v2") and how it relates to published work; provenance of the code; and what the author has said publicly about the decoders.

| Project | Author | What it is | License |
|---|---|---|---|
| [OK1BR/skimmer-for-linux](https://github.com/OK1BR/skimmer-for-linux) | Richard Fakenberg, OK1BR | Native GTK4 multi-channel CW/RTTY skimmer, TCI client for [sdr-for-linux](https://github.com/OK1BR/sdr-for-linux); 1536 CW channels from one wideband IQ stream; spots back over TCI + CW-Skimmer-dialect telnet | GPL-3.0-or-later |

Summary: three CW engines — **v1** (classical threshold), **v2** (classical soft-decision semi-Markov Viterbi, the default), **DeepCW** (e04's published Conformer+CTC ONNX model). Exactly **one** neural model is used; CPU vs. CUDA is a user setting with automatic fallback to CPU, not a load-based switch. v2 has no direct published counterpart, but every ingredient has prior art; its closest ancestor is E. L. Bell's 1977 Bayesian manual-Morse decoder, which made the opposite design trade (speed, fading amplitude and Morse grammar inside the hidden state). The code cites no sources. The repository is human-directed agentic development (Claude co-author trailer on 205 of 211 commits, all 17 v2 commits).

---

## 1. Engine selection

`src/engine/pipeline.c:262` (`cw_engine_pick`): config `[decode] engine` (Preferences → Decoding), overridden by `SKIM_CW_ENGINE=v1|v2|deepcw` (legacy `SKIM_CW_V1=1`). If DeepCW is chosen but the ONNX Runtime library or the model file is missing, the pipeline logs a warning and **falls back to v2** — an availability check at pipeline build, not a load-based switch.

| Engine | File | Type |
|---|---|---|
| v1 | `src/engine/decode_cw.c` (583 lines) | Envelope → dual-rate level trackers → Schmitt trigger → run-length dot/dash classification with an adaptive dit EMA → Morse LUT. Kept as fallback. |
| **v2** (default) | `src/engine/decode_cw_v2.c` (1751 lines) | Soft-decision semi-Markov Viterbi (§3). |
| DeepCW | `src/engine/decode_deepcw.c` (1415) + `ort_shim.c` (343) | Neural, ONNX Runtime via `dlopen` (§2). |

No component adapts to CPU load. Cost is bounded by DeepCW's energy pre-gate (≥ 6 dB keyed line over floor, `SKIM_DEEPCW_GATE_DB`) and the bounded ingest queue that drops whole IQ blocks on overload (`pipeline.c:4`).

## 2. DeepCW — one model, CPU or CUDA

### Model

- Single file: e04's `deepcw-engine` `model.onnx` — Conformer, 3.61 M params (15 MB), 3 Conv2d front-end layers + 6 blocks d=192, CTC over 42 classes; input `[batch,1,time,65]` log1p |STFT|, 65 bins × 12.5 Hz (`docs/DEEPCW.md:33`). See also `nn-cw-decoders-denoisers.md` §1.
- Path: `SKIM_DEEPCW_MODEL`, else `~/.local/share/skimmer-for-linux/models/deepcw/model.onnx` (`decode_deepcw.c:176`). Kept out of git (AGPL-3.0); ONNX Runtime is `dlopen`-ed with a vendored MIT C header, never linked.
- e04's web-app models (`en`, `en_narrow`, `ja`, `cw_detect`) are unpublished and not used.
- One refcounted ORT session per process (`decode_deepcw.c:129`).
- Front end in the skimmer: the 250 Hz channel baseband → 20-point Hann DFT every 4 samples (80 ms window, 16 ms hop — a 6.7 % stretch of the trained 15 ms, verified OK 15–35 WPM) → ±5 bins kept per frame → 65-bin tile, peak-normalised (the model's InstanceNorm epsilon otherwise silences weak real-IQ channels), log1p → 10 s sliding window, greedy CTC, own commit rule (word-gap-based) plus gray draft tail.

### Device

- User choice: Preferences → Decoding → Device "CPU" / "GPU (CUDA)", persisted `[decode] device`; precedence `set_device()` > `SKIM_DEEPCW_DEVICE` > `cpu` (`decode_deepcw.c:195`). No auto-detection; default CPU.
- `skim_ort_session_new` appends the CUDA EP (device 0, `CreateCUDAProviderOptions` / `SessionOptionsAppendExecutionProvider_CUDA_V2`). On **any** failure (CPU-only runtime, no GPU, cuDNN unresolved, session refusal) it silently builds a CPU session with the same model and reports `"CPU (cuda unavailable: <reason>)"` (`ort_shim.c:166-214`). Arch's onnxruntime-cuda 1.29 needs `libcudnn.so.9` preloaded `RTLD_GLOBAL` (provider lacks the NEEDED entry).
- **Only behavioural difference:** inference tick per channel — 0.5 s on CUDA, 1.0 s on CPU (`decode_deepcw.c:645-651`, `SKIM_DEEPCW_TICK` overrides). Same 4 intra-op threads, 2 workers, batch 32, gate and commit rules on both.
- Measured (`docs/DEEPCW.md`): 80 m fixture 103 s wall on CUDA:0 vs 190 s on CPU; CPU cost ~2.2–2.8 ms per channel-second batched; all 1536 channels continuously is impossible on CPU, hence the gate.

## 3. v2 — the classical decoder

### Pipeline (from `decode_cw_v2.c`)

1. **Envelope** |IQ| at 250 Hz, 3-tap moving average.
2. **v1 plumbing:** peak tracker (instant attack, 0.8 s release), floor tracker (0.3 s), hysteresis squelch (open at peak > 4× floor, close < 2.6×), keying-duty test.
3. **Per-sample LLR** (`soft_step`), average of two views:
   - *span*: `5·(m − mid)/(µ_mark − µ_space)` clamped ±2.5; µ_mark is a fast decaying peak (0.35 s release) that follows a QSB trough; µ_space learns only from clearly space-like samples.
   - *Rayleigh*: z = m / (µ_space/1.2533); `3.3·(z²/2 − ln z − 2.89)` clamped — zero crossing z≈2.8 (pure noise exceeds it ~2 % of samples); a −18 dB in-dash notch sits at z≈5, i.e. "not noise". The average lets a sub-dit fade inside a dash carry ~zero evidence so the duration prior bridges it.
4. **Semi-Markov Viterbi** (`lattice_step`) over segments DIT, DAH, ESP, CSP, WSP, marks and spaces alternating. Segment score = ±Σ LLR (O(1) via a cumulative-sum ring, W=2048) + duration prior `−α·ln²(d/(ideal·dit))` (log-normal shape; ideals 1/3/1/3/7 dits, α = 10/10/10/6/2.5) − fixed per-segment cost 0.5 ("MDL-style anti-chatter"). Overlapping duration windows (dit 0.6–2.6, dah 1.6–5.0 dits) so a stale clock does not hard-misfile; ESP floor 0.7 dit (0.5 while `elem_err` > 0.2) rejects sub-dit flutter.
5. **Fixed-lag commit** (`lattice_commit`): traceback, commit segments older than 8 dits (4 dits on a healthy signal), every 8 samples.
6. **Live emission:** if the best head hypothesis has a space running since the last commit, emit the char at 0.867·csp dits and the word space at 1.2·√(csp·wsp) — the last char of an over has no closing mark. Over break at 16 dits.
7. **Dit clock:** bootstrap by clustering the first 8 Schmitt marks; EMA on committed elements (gain 0.15, 0.30 while `elem_err` > 0.2); **re-lock** from a 6-mark ring (bimodal → low cluster; unimodal → disambiguated by a space-ring "element-gap witness"); **watchdogs** reset the clock after 16 dahs or 24 dits in a row; carrier detection (> max(8 dits, 0.8 s) solid).
8. **Fist model** (`fist_learn`): last 24 gaps ≥ 1.6 dit, 2-means in log domain seeded from quartiles (label-free, avoids self-reinforcement), accepted if ratio ≥ 1.55; blends char/word gap centres (gain 0.25) which move priors, search windows and live-emission thresholds.
9. **Pre-roll replay:** 2 s ring of envelope samples replayed through the soft path when the channel wakes with a usable clock, recovering the head of an over eaten by the squelch/bootstrap.
10. **Tone offset:** lag-1 conjugate-product phase, EMA 0.01 (an unweighted Kay-type estimator).
11. WPM reported from (dit + mean element space)/2 — cancels the soft-edge bias.

Removed in git (`e10840f`, `ba12f77`) but still compiled in: an optional neural "reader" (`cw_reader.c`) armed only by `SKIM_CW_READER=<blob>`, no blob shipped (§6).

### How the lattice decides (walkthrough)

Added 2026-10-06 from a read of `soft_step`, `lattice_step`, `lattice_head`, `lattice_commit` and `fist_learn`.

**Per-sample evidence.** Each envelope sample `m` becomes a mark-vs-space score `llr = ½·(span + rayleigh)`:

- *Span view:* `5·(m − mid)/(µ_mark − µ_space)`, clamped to ±2.5, with `mid` halfway between the two trackers. µ_mark rises instantly and decays in about 0.35 s, so it follows a QSB fade down and faded marks keep positive evidence. It is floored at 1.5·µ_space so a long pause cannot collapse the midpoint into the noise. µ_space learns only from samples below `µ_space + 0.25·(µ_mark − µ_space)`, so the edges of a fade cannot drag the midpoint up under the trough. On its own this view cannot tell a −18 dB notch inside a dash from a real space.
- *Rayleigh view:* `z = m/σ` with `σ = µ_space/1.2533` (the mean of a Rayleigh variable is σ·√(π/2)). The score `3.3·(z²/2 − ln z − 2.89)`, clamped, is the negative log of the Rayleigh density, i.e. how surprising the sample is as pure noise, offset to cross zero at z ≈ 2.8. Noise exceeds that on about 2 % of samples. A notch inside a dash still sits at z ≈ 5 ("not noise"), and a real space sits on the floor. This is a noise-surprise score, not a Rician-vs-Rayleigh likelihood ratio.
- The average gives a short in-dash fade roughly zero evidence either way, which leaves the decision to the duration prior.

**Recurrence.** The signal is split into segments that alternate mark/space, typed DIT, DAH | ESP, CSP, WSP. Two best-path scores are kept per sample, one for paths that end in a mark and one for paths that end in a space:

```
Bm(t) = max over {DIT,DAH}, d:     Bs(t−d) + Σ llr(t−d..t] + P(type, d)
Bs(t) = max over {ESP,CSP,WSP}, d: Bm(t−d) − Σ llr(t−d..t] + P(type, d)
P(type, d) = −α_type · ln²(d / (ideal_type · dit)) − 0.5
```

- *Ideals* are 1/3/1/3/7 dits. The CSP and WSP ideals are the fist-model centres.
- *α* is 10 for DIT, DAH and ESP (keying is rigid), 6 for CSP and 2.5 for WSP (spacing is sloppy). For example, a dit 1.5× too long costs 10·ln²1.5 ≈ 1.6 nats, worth about one sample of full-strength evidence.
- *The −0.5 per segment* is a fixed cost against chatter: a boundary has to be paid for with evidence. This is the BIC/MDL penalty of optimal partitioning.
- *Segment sums* are O(1) as differences of a cumulative-sum ring (W = 2048 samples). Back-pointers (`bd_*` length, `bt_*` type) are stored per sample.
- *Search windows* in dits: DIT 0.6–2.6 and DAH 1.6–5.0, overlapping on purpose so a stale clock is decided by the prior instead of a hard cutoff; ESP 0.7–2.6, with the floor lowered to 0.5 while `elem_err` > 0.2; CSP 1.6–1.833·csp; WSP 0.571·wsp–17. At 20 WPM (dit ≈ 15 samples) that is a few hundred candidate lengths per sample, paid only on active channels.
- Inference is exact max-product over every segment length, with no beam pruning. That is affordable because there are only 5 types and no speed or letter state.

**Commit and output.** Every 8 samples, `lattice_head` picks the best current hypothesis: a boundary at τ plus the segment still in progress, scored by evidence only. `lattice_commit` traces the back-pointers to the last committed boundary and commits the segments that ended more than the lag ago. The lag is 4 dits when µ_mark > 0.6·peak and `elem_err` < 0.2, otherwise 8. Committed marks shift into a binary code that the Morse table looks up; CSP and WSP emit the character (WSP also the space). *Live emission:* if the best head shows a space running since the last commit, the character is emitted at 0.867·csp dits and the word space at 1.2·√(csp·wsp) dits. The last character of an over has no closing mark to wait for. A 16-dit space closes the over and restarts the lattice.

**State kept outside the lattice.**
- *Dit clock:* an EMA over committed elements (a dah counts as d/3; gain 0.15, or 0.30 while `elem_err` > 0.2), plus the re-lock ring, the streak watchdogs, the carrier rule and the pre-roll replay listed above.
- *Fist model:* the last 24 committed gaps of at least 1.6 dits, as log-durations, refit by 2-means every 4 new gaps. The clusters are seeded from the quartiles, so the model's own labels cannot reinforce themselves. A fit is accepted when both clusters have ≥ 3 members and are ≥ 1.55× apart. It then blends in with gain 0.25, clamped to csp 2.4–4.8 and wsp 5–11 dits, with wsp ≥ 1.6·csp.

In model terms, v2 is a Viterbi decoder over an explicit-duration HMM with log-normal-shaped duration penalties, which is the same as typed optimal partitioning with an MDL penalty, followed by a fixed-lag traceback. The textbook part is the lattice. The two-view LLR and the state kept outside the lattice are its own.

### Prior art

**Bell, NPS 1977** — *Optimal Bayesian estimation of the state of a probabilistically mapped memory-conditional Markov process with application to manual Morse decoding*. Read through AG1LE's faithful C++ transcription of the FORTRAN ([ag1le/morse-wip](https://github.com/ag1le/morse-wip), GPL-3.0):

- 5 ms envelope samples (200 Hz).
- 6 element states: dit, dah, e-spc, chr-spc, wrd-spc, pause; nominal 1/3/1/3/7/14 (`kimap`).
- **Speed is hidden state:** 5 speed-change branches per element boundary with probabilities 0.1/0.2/0.4/0.2/0.1 (0.15/0.2/0.3/0.2/0.15 for char-space/pause), range 10–60 WPM (`spdtr.cxx`, `rtrans`); speed changes only at element boundaries.
- **Grammar:** element transition matrix conditioned on the previous element (`elemtr`; e.g. after a dot: e-spc 0.581, chr-spc 0.335, wrd-spc 0.069, pause 0.015) and a letter state walking the Morse tree (`memfcn`, up to 400 entries) — paths can only spell valid characters.
- Duration enters through a duration-conditioned keystate transition probability with exponential tails (`xtrans.cxx`).
- **Per-path Kalman filter** on signal amplitude (fading model; `kalfil.cxx`, `model.cxx`) — the "exponentially expanding set of Kalman filters on a trellis".
- Sum-product posterior with beam pruning: keep paths until 0.99 cumulative probability, 7–25 paths × 30 successor states (`savep.cxx`); output after a fixed 1 s delay (`NDELAY 200`).
- AG1LE's finding: better than fldigi's legacy decoder in deep QSB and weak signals; noise estimator failed to track real noise ([blog](http://ag1le.blogspot.com/2013/01/towards-bayesian-morse-decoder.html), [part 2](http://ag1le.blogspot.com/2013/12/new-morse-decoder-part-2.html), [part 4](https://ag1le.blogspot.com/2014/06/new-morse-decoder-part-4.html)). LA1K's [cwhorse](https://github.com/la1k/cwhorse) planned to build a skimmer on it.

**D. L. Mills, University of Maryland TR-554, July 1977** — *Real-Time Recognition of Manual Morse Telegraphy Using Nonlinear Estimation and Viterbi Decoding* (DTIC ADA051001): matched filtering + Viterbi over a Markov model with a-priori and transition probabilities for the whole alphabet, on an LSI-11. Author per the DTIC cover: D. L. Mills (David L. Mills, later known for NTP; the system targets his DCN network on an LSI-11).

**Gold 1959** — *Machine recognition of hand-sent Morse code*, IRE Trans. IT 5(1):17–24, MIT Lincoln Lab. Founding work on adaptive timing for hand-sent Morse.

**RSCW (PA3FWM)** — mix to 0 Hz, matched filter, soft values, Viterbi-like pruned ML search over dibits; emits text **when all surviving paths agree on a prefix** (survivor convergence) instead of a fixed lag. Requires known speed and machine timing.

**Johnson & Willsky, UAI 2010 (HDP-HSMM)** — uses learning Morse patterns as a demonstration: an HSMM with explicit durations separates three states where a plain HMM finds two. Direct academic precedent for duration modelling being what disambiguates dit/dah.

**HSMM theory** — Yu, *Hidden semi-Markov models*, Artificial Intelligence 174 (2010) and the 2015 Elsevier book (explicit-duration Viterbi and its cost); Levinson 1986 (continuous duration densities; log-normal is a standard choice, e.g. for word durations in speech recognisers); Rabiner 1989 tutorial (explicit-duration HMMs).

**Changepoint detection** — v2's lattice is Optimal Partitioning (Jackson et al. 2005) with typed segments; SEG_COST is the BIC/MDL per-segment penalty; cumulative-sum segment costs are standard there; PELT (Killick et al. 2012) is the pruned linear-time variant.

**Fixed-lag decision** — Forney, *The Viterbi Algorithm*, Proc. IEEE 61 (1973): survivor truncation depth.

**Tone offset** — Kay, *A fast and accurate single frequency estimator*, IEEE Trans. ASSP 37(12) (1989): weighted phase-difference estimator.

**Classical neighbours** — fldigi (`src/cw_rtty/cw.cxx`): attack/decay averages, hysteresis thresholds at sig − 0.2·Δ / noise + 0.7·Δ, speed from a moving average of (dot+dash)/2 pairs, optional SOM classifier — **v1 is this family**. ggmorse: Goertzel + threshold optimisation. Wang, Sun & Jia 2017 (J. Signal Processing 33(11)): clustering of element durations + binary-tree lookup (cf. v2's bootstrap and fist 2-means).

**CW Skimmer (VE3NEA)** — the decoder itself is documented only as "based on the methods of Bayesian statistics"; see §3a for everything public around it. VE3NEA's advice to AG1LE — compute the probability that the signal is present rather than a hard decision per sample — is exactly v2's soft-LLR approach.

### 3a. CW Skimmer — what is public

Collected 2026-10-03 from VE3NEA's own pages and repositories. No CW Skimmer decoder source or algorithm paper is published.

- **CW Skimmer** ([page](https://dxatlas.com/CwSkimmer/), [manual](https://dxatlas.com/CwSkimmer/Files/CwSkimmer.pdf)): "a very sensitive CW decoding algorithm based on the methods of Bayesian statistics"; all signals in the passband decoded in parallel, up to 700 on a 3 GHz P4. Callsigns are spotted only after validation: Master.dta (Super Check Partial) / watch list, typical / unusual / suspicious callsign patterns, prefix in an ITU block that is not allocated; four validation levels (Minimal, Normal, Aggressive, Paranoid). Spot comments carry key-on SNR in 500 Hz averaged over QSB, and WPM. DSP processor with noise blanker, non-"breathing" AGC, and an "Anti-Click" function that removes key clicks from the waterfall. Neither the page nor the manual states the text latency.
- **Morse Expert** (Android, [page](https://ve3nea.github.io/MorseExpert/)): "Decoding is performed using the same algorithms as used in CW Skimmer." 12–45 WPM, 300–1100 Hz, auto pitch; if several signals are in the passband it switches between them automatically. A "Ham Radio QSO" mode adds post-processing that improves word segmentation and highlights callsigns and keywords — i.e. some language-level knowledge sits on top of the decoder. Closed source (the GitHub repo holds only the web page).
- **Gritty** (VE3NEA's RTTY decoder, [page](https://www.dxatlas.com/Gritty)) is the only VE3NEA product whose Bayesian decoder is described: per-bit error probabilities, characters color-highlighted by reliability, a squelch driven by error probability rather than signal amplitude, and callsign readings compared bit by bit and merged with the Bayes formula (also exchange numbers, CQ/DE keywords, shift errors). These features are documented for Gritty, **not** for CW Skimmer; that CW Skimmer does the same is plausible but unconfirmed. (An earlier version of this report attributed them to CW Skimmer.)
- **Rocky** ([advanced](https://dxatlas.com/Rocky/Advanced.asp)): the key-click filter is spectral subtraction — an estimate of the click power density is subtracted from the signal's power spectrum, with some de-noising side effect. The "Super Resolution" filter is based on "time-frequency surface re-parameterization". The click-estimation method is not described.
- **VE3NEA/DeepCW** ([repo](https://github.com/VE3NEA/DeepCW), MIT, Oct 2024; details in `nn-cw-decoders-denoisers.md` §3): the deep decoder (2× Conv2D + max-pool, Dense 64, stateful LSTM 256, CTC; 3 extra frames on each side of a block). Important for benchmarking: `accuracy_charts.ipynb` contains **CW Skimmer's character error rates measured on the same synthetic data** (hand key and paddle; 12/18/24… WPM; Doppler 0.1/0.3/1/3 Hz; SNR −16…+50 dB in 500 Hz), and `error_rate.ipynb` computes the **theoretical minimum error rate** (Rayleigh-vs-Rice OOK detection, Morse-code statistics from CW Skimmer decodes, Rayleigh-fading marginalisation). The data generator's text statistics come from a large corpus of CW Skimmer decodes. This is the only public quantitative CW Skimmer benchmark found, and the natural yardstick for v2.
- **Other VE3NEA repos** (HamCockpit, SkyRoof, VE3NEA.SkySignals, JTSkimmer, MorseRunner, …): no CW decoder code.
- **Bayesian background**: VE3NEA's suggestion to AG1LE (soft signal-present probability per sample) is quoted on [AG1LE's blog, Jan 2013](http://ag1le.blogspot.com/2013/01/towards-bayesian-morse-decoder.html). MacKay's *Information Theory, Inference, and Learning Algorithms* is [free online](http://www.inference.org.uk/itprnn/book.pdf); relevant parts for v2: ch. 2 (probability, entropy, inference), Part IV, notably exact marginalisation in trellises (forward–backward / sum-product — the route to per-character posteriors on v2's lattice), clustering (cf. the fist 2-means) and useful distributions (log-normal).
- **Datasets / ML context**: AG1LE's Kaggle *Morse Learning Machine* challenges with KL7NA ([ARRL news](https://www.arrl.org/news/morse-learning-machine-challenge-catching-on-with-hams), [blog](http://ag1le.blogspot.com/2015/01/morse-learning-machine-v1-challenge.html)); AG1LE's 2019–2020 deep-learning posts ([1](https://ag1le.blogspot.com/2019/02/training-computer-to-listen-and-decode.html), [2](https://ag1le.blogspot.com/2019/02/performance-characteristics-of-ml-morse.html), [3](http://ag1le.blogspot.com/2020/04/new-real-time-deep-learning-morse.html)); Dey, Chugg & Beerel, *Morse Code Datasets for Machine Learning*, 2018 ([arXiv:1807.04239](https://arxiv.org/abs/1807.04239)); a combined CW detection + decoding model ([ResearchGate 344064119](https://www.researchgate.net/publication/344064119), not read — 403).

Implication for v2's ideas list: idea 5 — **forward–backward on the existing semi-Markov lattice** to get per-character posterior probabilities, enabling a Gritty-style error-probability squelch and Bayesian merging of repeated callsign readings (roughly 2× lattice cost). Benchmark v2 and DeepCW on VE3NEA's generator against the published CW Skimmer error rates.

#### Forum and community record (added 2026-10-06)

Searched 2026-10-06: groups.io (winfldigi, hamcockpit, RBN-OPS, FlexRadioSmartSDR), the SDC Google group, the cqham.ru SDC thread, the FlexRadio community and SDR-Radio forums, AG1LE's blog, the older manuals and briefing slides (W3OA 2008, N4ZR NCJ 2009, N6TV CTU 2018, the CW Skimmer 1.3 German help), and web searches covering Facebook and X. Facebook and X returned nothing indexed. Neither CW Skimmer's nor SDC's decoding algorithm is described anywhere.

- **Per-signal decoders, not a channel bank.** The manual says CW Skimmer "creates a new CW decoder for every CW signal in the receiver passband". "Max Number of CW Decoders" adapts to the available CPU by default. (skimmer-for-linux instead runs a fixed bank of 1536 channels.)
- **Median filtering in the spectrum** ([winfldigi #9236](https://groups.io/g/winfldigi/topic/cwskimmer_algorithm/8018592), N7AIG, 2014-07-01). CW Skimmer uses a median filter across FFT bins to even out the background level, "confirmed several years ago after I mentioned this observation to Alex". N7AIG also guesses, without confirmation, that a median filter over time in each FFT channel removes key clicks.
- **Speed ceiling** (same post). Performance "degrades remarkably strongly" around 60 WPM and above, where classical decoders do well. A bounded set of speed hypotheses would explain this: Bell's speed state spans 10–60 WPM, and Morse Expert is specified for 12–45 WPM. That link is an inference, not a confirmed fact.
- **AGC and per-character confidence** (manual). The AGC "tracks both the upper and lower ends of signal's dynamic range", loosely like v2's peak and floor trackers. Characters "decoded at a very low SNR are printed in gray or pale red / pink / blue", so the decoder keeps some per-character reliability, which v2 does not have. A message analyzer looks for CQ, DE, TEST etc. to tell running from S&P and own call from correspondent.
- **Callsign syntax** ([RBN-OPS #3058](https://groups.io/g/RBN-OPS/topic/new_info_on_callsign/31697226), N4ZR quoting VE3NEA with permission, 2019-05-21). A valid call is a string that starts with one of "@", "@@", "#@", "#@@", followed by 1–4 digits and 1–6 letters. Nothing else is ever recognised as a call, even if a pattern for it is added to the patterns file. Uncommon patterns need more repeated readings, and how many depends on the validation level.
- **VE3NEA's method in his own words.** To AG1LE ([blog, 2013](http://ag1le.blogspot.com/2013/01/towards-bayesian-morse-decoder.html)): approach every problem in the Bayesian framework; instead of a hard signal-present decision per sample, compute its probability and pass it on through Bayes' formula "all the way to the word recognition unit". He worked on the problem for 8 years and tried hundreds of algorithms. On [hamcockpit #214](https://groups.io/g/hamcockpit/topic/decoder/75082374) (2021-01-21) he names MacKay's *Information Theory, Inference, and Learning Algorithms* as the book he learned Bayesian statistics from. Before that he had tried classical DSP alone, from Steven W. Smith's *The Scientist and Engineer's Guide to Digital Signal Processing*, whose algorithms "need to be combined with the statistical approach". In the same thread: "I believe in sharing ideas, not code". In June 2020 ([#131](https://groups.io/g/hamcockpit/topic/decoder/75082374), [#141](https://groups.io/g/hamcockpit/message/141)) he planned a multi-channel CW decoder for Ham Cockpit, packaged as a DLL inside a plugin, to eventually replace CW Skimmer. No such plugin is public.
- **Morse Expert** ([announcement](https://groups.io/g/FlexRadioSmartSDR/topic/morse_expert_cw_decoder/79697533), 2021-01-15): decoding uses "the algorithms used in CW Skimmer, with a number of improvements".
- **CW Skimmer is not developed further.** An RBN-OPS post from March 2024 ([#7160](https://groups.io/g/RBN-OPS/topic/sdc_skimmer/104791372)) quotes someone, apparently VE3NEA, saying the programs were written so long ago that their development tools are obsolete, "so even if something turns up, Skimmer won't be changing".

#### SDC (UT4LW) — what is public

SDC (Software Defined Connectors) is by Yuri Pavlov, UT4LW. Its skimmer (the "SKM server") is CW, RTTY and BPSK, single band, and fed with IQ over TCI or over a virtual audio cable. Sources: the [SDC manual](http://sdc.qrz.ru/doc/SDCen.pdf), the [Flex guide](https://www.lw-sdc.com/wp-content/uploads/2024/04/SDC-SKIMMER-WITH-FLEX-RADIO.pdf), the [SDC Google group](https://groups.google.com/g/sdc-ut4lw) and forum posts. No algorithm is described anywhere.

- **Input** (UT4LW, [SDC group, 2026-09-23](https://groups.google.com/g/sdc-ut4lw/c/LVUGTl74o_w)): a 32-bit IQ stream passed from TCI to the skimmer "without any conversion". Weak signals that disappear point to a resampler or bit-depth change in the audio route.
- **Detector, then decoders.** The status bar counts "active decoders". A "Signal/Noise stations detect" setting is the S/N at which a decoder is started. A decoder start "Delay" reduces interference "but can distort the first transmission". That is the same head-of-over loss v2's pre-roll replay recovers.
- **Text cleanup.** "Remove noise Letters (E, I)", similar to v2's lone-E/T rule.
- **Validation.** Repetition counts set separately for strong signal with call in Master.dta, weak signal with call in Master.dta, and call not in Master.dta; a separate count for calls without CQ/TEST; regex formats for special calls; a black list; a minimum S/N for spotting. "Decoded call signs" are the readings that did not pass these checks.
- **Two decoders, one design** (UT4LW, [SDC group, 2024-01-28](https://groups.google.com/g/sdc-ut4lw/c/jFYcSSjdbwc)): the skimmer's and the single-signal decoder's programs "are approximately the same"; the skimmer is tuned for low CPU load, the single decoder for decoding quality.
- **Claims, no method.** The [SDC 9.00 release note](https://eesdr.com/en/13-news-ru/172-new-sdc-9-00) claims less CPU and "2 times higher accuracy than the closest competitor". UT4LW ([FlexRadio community, 2023-03](https://community.flexradio.com/discussion/comment/20602472)): SDC "decodes better at high speeds and is not afraid of sudden speed changes", though it may lose on very weak signals. In the same thread EI4KF finds it better than CW Skimmer at putting calls on screen but less accurate as a general CW decoder. UT4LW does not allow SDC to feed the RBN (RBN-OPS #7161, 2024).

#### Public hints for v2's design

The strongest lead is VE3NEA's own keying model in [DeepCW](https://github.com/VE3NEA/DeepCW) (`keying_stats.py`, written from `data_generation.ipynb`). It is how he generates realistic training CW:

- **Log-normal element lengths.** Each length is `dit · exp(N(μ, σ))`, with log-means giving 1/3/1/3/7 dits for paddle, Vibroplex and computer keying ("element lengths have log-normal distribution"). The hand-key model stretches dashes and character gaps to about 4.5 dits. That is the same shape as v2's duration penalty `−α·ln²(d/ideal)`, where α = 1/(2σ²).
- **Same idea of a fist.** The keying styles are HandKey (all elements variable), Vibroplex (dashes and spaces variable), Paddle (char and word spaces variable) and Computer (all accurate). The paddle spreads are σ = 0.05 for dot and element space and 0.016 for dash, against 0.2 for character and word space. This matches v2's "keying is the rigid part of a fist, spacing is the sloppy one".
- **Same edge bias.** An `on_off_imbalance` term (σ = 0.1 dit) lengthens marks and shortens spaces. v2 cancels that bias by reporting WPM from (dit + esp)/2.
- **Different numbers.** v2's α = 10/10/10/6/2.5 corresponds to σ ≈ 0.22/0.22/0.22/0.29/0.45. DeepCW's paddle values are σ = 0.05/0.016/0.05/0.2/0.2 and its hand-key values 0.15/0.3/0.2/0.3/0.2. The family matches; nothing was copied.

Log-normal durations are also standard in speech recognition, so this is a plausible source of v2's prior, not a proven one. The soft per-sample evidence idea is public in VE3NEA's 2013 advice to AG1LE. What VE3NEA's decoders have and v2 lacks are probabilities carried through to characters and words: grey low-confidence characters in CW Skimmer, and Gritty's error-probability squelch and Bayesian merging of repeated callsign readings.

### 3b. v2 vs. AG1LE's port of Bell's decoder (patched fldigi 3.21.77)

Compared 2026-10-05 from source: [ag1le/morse-wip](https://github.com/ag1le/morse-wip) (GPL-3) — Bell's 1977 FORTRAN hand-transcribed to C/C++ by AG1LE in 2012–14 ("bmorse") — and the patched fldigi it ships as `examples/fldigi-3.21.77.bayes.v3.tar.gz`. The decoder **never reached upstream fldigi** (no trace in the w1hkj/fldigi tree); in the fork it is switched on by reusing fldigi's "SOM decoding" option, and `cw.cxx` feeds `noise_()` + `proces_()` instead of the classical keyer.

| | AG1LE / Bell (patched fldigi) | skimmer-for-linux v2 |
|---|---|---|
| Origin | Bell's NPS PhD code, hand-ported; research fork | written from scratch 2026 (Claude-assisted); production; no sources cited |
| Channels | one (operator-selected tone) | 1536 from one wideband IQ stream |
| Pre-detection filter | fldigi mixer → FIR/FFT low-pass with **cutoff tied to speed** (`CWspeed/1.2` Hz, roughly matched) → `abs()` → moving average → 200 Hz | fixed **125 Hz** channel → `abs()` → 3-tap MA at 250 Hz; speed-tied narrow filter only as opt-in `SKIM_TONE_FOCUS` |
| Normalisation | fast-attack/slow-decay peak; envelope divided by it, clamped 0..1 | µ_mark/µ_space trackers + envelope peak/floor |
| Noise estimate | minimum statistics over 1 s and 0.25 s windows, slowly averaged; `rn = 0.3·floor`, observation `z = 1.1·(env − 2.4·floor − 0.05)` — AG1LE found it does not track real noise | EMA of clearly low samples (biased low on pure noise) |
| Observation model | Gaussian measurement with a **per-path Kalman-filtered amplitude** (gain/variance depend on element type and elapsed duration) | averaged span + Rayleigh LLR with global trackers |
| State | 6 element types (incl. pause) × 5 speed branches = 30 successors per path, plus a **letter state** walking the Morse tree (`memfcn`) | 5 segment types; no letter state, no speed state |
| Duration model | duration- and speed-conditioned key-transition probability (`xtrans`), exponential tails | unnormalised log-normal-shaped penalty + fixed segment cost, overlapping windows |
| Grammar | gap-type transitions conditioned on the previous element (`elemtr`, e.g. after a dot: e-spc 0.581, chr-spc 0.335, wrd-spc 0.069); only valid characters can be spelled | mark/space alternation only; invalid codes assembled then dropped |
| Speed | **hidden state**, 10–60 WPM, changes only at element boundaries (`rtrans` 0.1/0.2/0.4/0.2/0.1); speed estimate is an output | external dit clock: EMA, re-lock with space-ratio witness, streak watchdogs, Schmitt bootstrap |
| Inference | forward **sum-product with beam pruning** (keep 7–30 paths up to 99 % probability mass) — path posteriors exist | **exact max-product** over segment durations; no pruning, no posteriors |
| Commit | **survivor convergence** within ≤ 1 s (`NDELAY` 200 × 5 ms, `trelis.cxx`); otherwise read the best path | fixed 4–8 dit lag + live emission from the head hypothesis |
| Squelch | fldigi amplitude metric vs. slider | hard envelope gate (peak > 4× floor) |
| Outputs | letter, element estimate, speed, path probability | text, WPM, SNR, timing-regularity "confidence" |
| Compute | ≈ 30 × 30 = 900 Kalman likelihoods per 5 ms, for one channel | O(segment window) per sample on active channels only; ≈ 60× realtime band-wide |
| Testing | TCL CER-vs-SNR sweeps into SQLite | meson gates, recorded-IQ replays, live contests |
| Track record | better than fldigi's classic decoder in deep QSB and weak signals ([blog, part 4](https://ag1le.blogspot.com/2014/06/new-morse-decoder-part-4.html)) | better than v1 on live data; not measured against CW Skimmer |

**Bell/AG1LE has, v2 lacks:** speed inside the model (v2's re-lock/watchdog/bootstrap heuristics compensate for its absence); grammar (gap-type priors, Morse-tree validity); path posteriors; commit at survivor convergence; per-path amplitude for fading; a speed-tied pre-detection filter.

**v2 has, Bell/AG1LE lacks:** exact duration search (Bell's beam can prune the true path); robustness tuned on real signals (pre-roll replay, fist model, carrier detection, turnaround recovery) — the kind of real-world failure where the port stalled, starting with its noise estimator; efficiency for 1536 channels; an exercised, tested code base.

**Shared weaknesses:** amplitude squelch at the front, crude noise estimation, and no principled noisy-envelope model (Bell: zero-mean Gaussian after subtracting 2.4× the floor; v2: heuristic two-view LLR).

**Worth taking into v2:** the letter tree and gap-type priors, speed as a small hypothesis bank, forward posteriors, survivor-convergence commit, the speed-tied pre-detection filter. **Not worth taking:** beam pruning over durations, the Gaussian subtraction model, the minimum-statistics estimator as written (Martin 2001 is the unbiased reference).

### 3c. ggmorse compared with the two trellis decoders

Compared 2026-10-05 from [ggerganov/ggmorse](https://github.com/ggerganov/ggmorse) (MIT) at commit `7b4822a` (`src/ggmorse.cpp`, `goertzel.h`, `stfft.h`). ggmorse uses **no Viterbi and no sequence search**: every frame it re-fits one speed and one threshold to the last 3 s of signal by grid search, then reads elements with a hard threshold.

How it works:
1. **Front end:** audio resampled to 4 kHz. Pitch: 512-point FFT (≈ 7.8 Hz bins) over a 3 s history, strongest frequency in 200–1200 Hz — one pitch, so one signal. Envelope: sliding **Goertzel filter, 32 ms Hamming window** (128 samples, ≈ 30 Hz wide) at that pitch, outputting power, then downsampled.
2. **Grid search every frame** (128 samples = 32 ms) over the whole 3 s window: speed 5–55 WPM (coarse steps of 10, then ±2 around the last estimate in steps of 1) × threshold 10–90 % of the window mean (coarse 20 %, then ±10 % in steps of 2). For each candidate: threshold into intervals, mark = dah if longer than 2 dits, rescale dots and dahs to their own averages, cost = mean squared deviation of dots from 1, dahs from 3 and element gaps from 1; penalty if dah/dot is outside 2.5–3.5.
3. **Decoding** only if the best cost < 1.0. Elements are read from a slice inside the window (about one third in, or five sixths once the speed has been stable); gaps go to the nearest of 1/3/7 dits; unknown codes print `?`.

| | ggmorse | Bell / AG1LE (patched fldigi) | skimmer-for-linux v2 |
|---|---|---|---|
| Family | block fit by grid search over (speed, threshold); hard decisions | Bayesian tree / beam decoder, sum-product; reduces to Viterbi for finite memory | exact semi-Markov Viterbi, max-product over segment durations |
| Signals | one (strongest pitch in 200–1200 Hz) | one (operator-tuned) | 1536 channels |
| Envelope | sliding Goertzel, 32 ms Hamming (≈ 30 Hz), power | speed-tied low-pass → magnitude, 200 Hz | 125 Hz channel → magnitude → 3-tap MA, 250 Hz |
| Mark/space decision | hard threshold, re-fitted each frame | soft: Gaussian likelihood with per-path Kalman amplitude | soft: heuristic two-view LLR per sample |
| Speed | best grid fit over the window, 1 WPM resolution | hidden state, changes at element boundaries | external EMA, re-lock, watchdogs |
| Timing model | fixed ideals 1/3/1/3/7, squared error after normalising to averages | duration-dependent transition probability, exponential tails | log-normal-shaped penalty + segment cost + learned fist model |
| Grammar | none (invalid codes → `?`) | gap-type priors + Morse-tree validity | alternation only |
| Probabilities | none (one fit cost per window) | path posteriors | none |
| Squelch | **goodness of fit** (timing cost < 1) | amplitude | amplitude (peak > 4× floor) |
| Delay | ≈ 1–2.5 s (decoded slice inside a 3 s window) | survivor convergence, ≤ 1 s | 4–8 dits + early display |
| Fading | threshold re-fitted every 32 ms over 3 s; nothing per element | per-path Kalman amplitude | fast decaying peak, two-view LLR |
| Hand-keyed fists | poor: one speed and threshold per window, dah = mark > 2 dits | speed states absorb drift, exponential tails | overlapping windows, learned gap centres, re-lock |
| Compute | ≈ 85 (speed, threshold) candidates × 3 s window, every 32 ms, one signal | ≈ 900 Kalman likelihoods per 5 ms, one signal | O(segment window) per sample on active channels |
| Purpose | simple, robust decoding from a microphone | research-grade Bayesian decoding | multi-channel skimming, RBN spots |

**Worth taking into v2:**
1. **Goodness-of-fit squelch** — decode only when the window looks like Morse (timing cost below a bound), whatever the amplitude; the opposite of v2's 4× envelope gate and close to the "squelch on error probability" principle of VE3NEA's Gritty. A cheap model-based gate for v2's front end.
2. **Speed from a whole-window fit** — analysis-by-synthesis over a few seconds is robust to the failures v2 patches with heuristics (stale clock after a QSO turnaround, dits read as dahs). Useful to seed or check v2's dit clock, e.g. run on the pre-roll ring when a channel wakes; not a replacement for soft decoding.
3. **A narrower envelope filter** — ≈ 30 Hz vs. v2's 125 Hz channel; another argument for narrow pre-detection filtering (`SKIM_TONE_FOCUS`) or coherent segment evidence.

**Weaker than both trellis decoders:** hard thresholding loses faded-element evidence (what v2 was built to keep); one speed and threshold per window cannot follow fading inside the window or ragged hand keying; fixed dah boundary at 2 dits; no grammar, priors or probabilities; 1–2.5 s delay; single signal (many channels would mean one grid search per channel).

### What differs from the literature

- **Two-view averaged LLR** (span + Rayleigh surprise) to pass in-element fades — no precedent found. The Rayleigh term is a noise-surprise score, not a true Rician-vs-Rayleigh ratio.
- **Speed outside the model:** EMA + re-lock + space-ratio witness + streak watchdogs exist because speed is not a lattice state; Bell avoids this whole failure class by searching over speed.
- **No grammar:** only mark/space alternation; no gap-type transition priors and no Morse-tree validity, so codes that are not characters can be assembled.
- **Global amplitude tracking** rather than per-hypothesis.
- **Max-product with exact segment durations** over a 5-type state space, so no beam pruning is needed (Bell: sum-product + pruning).
- Engineering-only features with no literature counterpart: pre-roll replay, live emission from the head hypothesis, carrier detection, clock watchdogs.

### Ideas suggested by the prior art (untested)

1. Small parallel speed bank (e.g. ×0.7/×1/×1.4 of the current dit), switch on score margin — could replace much of the re-lock/watchdog logic at ~3× lattice cost on active channels only.
2. Gap-type transition priors (Bell/Mills statistics) and Morse-tree validity (~64-node tree carried along the path, or a penalty at CSP commit).
3. Proper Rician-vs-Rayleigh LLR, with a correction for the MA-induced sample correlation (per-sample LLR summation currently over-counts evidence; the gain K absorbs it empirically).
4. Survivor-convergence commit (RSCW, hardware Viterbi decoders) instead of a fixed 4–8 dit lag — lower latency on clean signals without losing fade protection.

A fuller soft-decision plan — calibrated and coherent segment evidence, a Watterson channel model with a Kalman gain tracker, forward–backward posteriors, a Bayes-factor squelch, callsign posteriors, impulse marking and where small networks fit — is worked out against SDRIAK's engine (v2 and v3) in `decoder_modules/cw_engine/ALGORITHM.md`, Level 5.

## 4. Documentation and citations in the code

- **No external citations** anywhere in v2, its commits or docs — no papers, URLs, authors or other decoders.
- Method names only: header "soft-decision semi-Markov Viterbi … log-normal duration priors" (`decode_cw_v2.c:1,11-12`), "MDL-style anti-chatter term" (`:92`), "2-means in the log domain, seeded from the ring's QUANTILES" (`:115`), "Rayleigh" (`:1255,1263`), "LLR", "traceback", "lag-committed". Fixed-lag Viterbi and the Kay-type estimator are not named.
- Justifications are internal: dated live incidents (9A170NT "7"→"G", EA1EYL's stretched CQ, 40 m QSO turnaround, UB7M "IISSESS", R3OM "YOTA"→"OTA"), own measurements, test-gate results. Introducing commit `cec6a73` follows the same pattern (gate: QSB 16 dB @ 0.31 Hz — v1 edit distance 14, v2 1; A/B replays).
- Stale: `decode_cw.c:18` and `decode_cw.h:4` still say an "HMM/Bayes" layer is planned — v2 is that layer.
- v2 has no design document (DeepCW has `docs/DEEPCW.md`).

## 5. Provenance

- All 17 commits touching `decode_cw_v2.c` (2026-07-15 → 07-19) carry `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`; 205 of the repo's 211 commits do. `CLAUDE.md` is a Claude Code working brief; comments record the maintainer's directions as dated quotes.
- Read as **human-directed agentic engineering with a strong measurement habit** (test gates with numbers, A/B replays on recorded IQ, live-failure-driven fixes, comments on rejected alternatives), not careless "vibe coding".
- Typical marks of the process: incident-by-incident accretion of heuristics compensating for a structural model gap (speed); first-principles design without prior-art review; many hand-tuned constants justified by single fixtures (LLR_K 5.0, LLR_MAX 2.5, SEG_ALPHA, SEG_COST 0.5, z≈2.8, streak limits 16/24, FIST_SEP 1.55) — overfitting risk; incident-diary comment style; loose ends (stale v1 comments, dead reader code).
- **Where the v2 idea came from** (added 2026-10-06 from the git history; no source in the repo names any prior art). Everything happened on 2026-07-15, all commits Claude co-authored:

  | Time (+0200) | Commit | Evidence |
  |---|---|---|
  | 00:41 | `73b5a6e` M0 scaffold, `docs/SCOPE.md` | M3 planned as "envelope → adaptive threshold → dot/dash timing → adaptive WPM → Morse; **HMM/Bayes for a ragged fist**". Reference code: fldigi ("to study before writing"); SDC and CW Skimmer only as "decode-quality benchmarks". |
  | 01:52 | `baa6908` M3 v1 | Classical fldigi-family decoder; header: "the planned HMM/Bayes layer for ragged fists replaces the run-length classifier". |
  | 16:09–19:50 | `565511a`, `326b887` | First on-air session and contest afternoon; 9A170NT decoded as "9A1G" (a faded trailing dit never crosses the threshold). The capture becomes the "oper" corpus. |
  | 20:24 | `fcf719e` | Status note: "Next: **HMM/Viterbi CW decoder v2** (QSB mutations — the recorded 'oper' sample is the corpus)". |
  | 21:28 | `cec6a73` | v2 lands, about an hour after the note. |

  Reading: the HMM/Bayes framing was a decision of the first plan, in the tradition of Bell and Mills (1977) and of CW Skimmer's "Bayesian statistics" label, with CW Skimmer as the declared target. The concrete trigger was one live failure of the hard threshold. None of Bell's defining parts appear (speed as hidden state, Kalman amplitude per path, Morse letter tree, sum-product with beam pruning), so v2 is not a port of Bell/AG1LE. Its vocabulary is that of speech recognition and changepoint detection (semi-Markov, log-normal duration priors, MDL penalty, LLR, lag-committed traceback). The likeliest source is general textbook knowledge, applied in one evening of agentic work steered at a specific failure. This is indirect evidence; only the author can confirm what he had in mind.
- A fork exists: [ok1hra/skimmer-for-linux](https://github.com/ok1hra/skimmer-for-linux) (Dan, OK1HRA; README states its changes were made with Claude Code).

## 6. Author's public statements (X, LinkedIn)

Read 2026-10-03: 17 posts from [x.com/ok1br](https://x.com/ok1br) (Posts tab) and 12 posts from [LinkedIn](https://www.linkedin.com/in/richard-fakenberg/recent-activity/all/) (Czech), back to July 2026. Paraphrased.

- **Background:** LinkedIn — software architect, backend / IoT / GPS telematics, C · GTK4 · MySQL · Linux, 15+ years. X bio — CW, contesting, homebrew; JO60TD; building a native Linux ham stack in C/GTK4 (sdr-for-linux, skimmer-for-linux, log-for-linux, linked over TCI). Tests on an ANAN G2E. One post refers to "nobody of us on the project" owning a radio model — at least sdr-for-linux has more than one contributor.
- **v2 launch** (0.1.0, X 2026-08-05 + LinkedIn): 600 s contest replay — 19 tabled stations vs 12 for v1; v1 lost the strongest signal in the segment, mutated SN1T → IN1T and invented a call not on the band; ~1.5× CPU. Lesson stated: the earliest decision in the pipeline (an up-front threshold) is the most expensive, an irreversible loss of information.
- **Removed neural reader** (X 2026-08-06, LinkedIn): input was symbolic on/off run durations, not audio; features were ratios to neighbouring elements (speed-invariant by design); TCN + CTC, ~310 k parameters, dependency-free C inference. Offline CER 0.13 → 0.03. On air it fixed the hard ~10 % and broke the easy ~90 % — a net loss despite the better average. Deleted: code, weights, a 3.1 GB training environment.
- **Unverified claim:** in the same post, the classical decoder reaches **2× the coverage of a "reference skimmer"** (unnamed, presumably CW Skimmer) with frequency agreement in single-digit Hz. No supporting measurement found in the repo.
- **DeepCW live** (X 2026-09-19/20): SAC CW on an RTX 5070, 1536 channels over 192 kHz of 20 m, ~90 stations tabled while logging; first contest hour exposed 4 bugs the recordings missed. 0.5.0 on a 20 m recording: DeepCW 10 stations vs 7 classical. The 0.5.0 post carries X's "Made with AI" label.
- **Interop** (LinkedIn, 0.4.1): a Swedish user ran it against SunSDR + ExpertSDR3 (works at 156/312 kHz) — first foreign TCI server. Reviewing the client against the spec and Thetis's TCI server source found 5 assumptions copied from his own server (e.g. payload length always equal to the header's); test suite 20 → 32 checks, 5 failing on the old code. Point made: one author writing both sides of a protocol agrees with himself even on his mistakes.
- **Other:** the waterfall + callsign column replaced the station table (190 lines deleted); RTTY 0.3.0 at 768 channels, 11 % CPU (SARTG WW RTTY).
- LinkedIn posts describe the work in the first person and do not mention Claude/AI; no post mentions Bell, HSMMs or other prior art.
- Not read: X Replies tab, LinkedIn activity older than the July sdr-for-linux 0.2.0 post, comments on others' posts.

## 7. Further reading

Collected 2026-10-04 as the reading list for improving v2 (benchmarking, front-end sensitivity, coherent segment evidence, posteriors and priors, speed tracking). "Free" means a full text is openly available; the DTIC/NPS reports are mirrored on the Internet Archive. Not yet digested.

### Manual-Morse decoding

| Work | Access | Relevance |
|---|---|---|
| E. L. Bell, *Optimal Bayesian estimation of the state of a probabilistically mapped memory-conditional Markov process with application to manual Morse decoding*, NPS PhD 1977 | free — [archive.org](https://archive.org/details/optimalbayesiane00bell) | speed as hidden state, per-path amplitude Kalman filters, element/letter grammar (§3 prior art); decoder is a Bayesian tree / M-path decoder that "reduces to the Viterbi decoder" for finite memory (pp. 159, 241) |
| E. L. Bell, *Processing of the Manual Morse Signal Using Optimal Linear Filtering, Smoothing and Decoding*, NPS 1975 | free — [archive.org DTIC_ADA019493](https://archive.org/details/DTIC_ADA019493) | random-telegraph signal model, Kalman filtering before envelope detection; **first Viterbi Morse decoder** (ch. VI): states dot / dash / element space / letter space, soft input from the smoothed post-detection Kalman output; pre-detection filtering estimated at ≥ 3 dB gain |
| D. L. Mills, *Real-Time Recognition of Manual Morse Telegraphy Using Nonlinear Estimation and Viterbi Decoding*, Univ. of Maryland TR-554, July 1977 | free — [archive.org DTIC_ADA051001](https://archive.org/details/DTIC_ADA051001) | matched filtering + Viterbi over an alphabet Markov model, real time on an LSI-11 — the closest published relative of v2. §2.5: a-priori and transition probabilities for **all valid received sequences** (Morse-tree validity); symbol-level (mark/space likelihoods from "ratio-weighted estimation" of timing parameters), not sample-level; **deliberately ignores signal amplitude** ("worthless and even a source of error" under severe multipath) — a caution for amplitude-based segment evidence |
| B. Gold, *Machine recognition of hand-sent Morse code*, IRE Trans. IT 5(1):17–24, 1959, DOI 10.1109/TIT.1959.1057478 | [IEEE](https://ieeexplore.ieee.org/abstract/document/1057478/) | founding work: MAUDE (Lincoln Lab), decisions at several levels — element durations, Morse code, elementary language properties; 90–95 % of 184 operators decoded. Footnote 3: MAUDE works on **log durations** (x = log₁₆/₁₅ y; ratios fluctuate less than differences) — the same choice as v2's log-domain duration priors. Its own references are mostly internal Lincoln Lab reports marked "not generally available" (Eisenstadt, Gold et al., *MAUDE*, Group Report 34-57, 1957; Maximon, Group Report 34-53, 1956; Van Hoosen, Quarterly Progress Report, 1958) |
| W. A. Althoff, *An Automatic Radiotelegraph Translator and Transcriber for Manually Sent Morse*, Master's thesis, NPS 1973 | free — [archive.org](https://archive.org/details/automaticradiote00alth) | NPS predecessor of Bell's work (no Viterbi/Markov model) |
| C. Gonzales, R. Vogler, *Automatic Radio Telegraph Translator and Transcriber*, Ham Radio, Nov 1971 | magazine archive | early amateur decoder (cited by Bell 1977) |
| C. R. Blair, *On Computer Transcription of Manual Morse*, Journal of the ACM, 1959, DOI 10.1145/320986.320997 | [ACM DL](https://dl.acm.org/doi/10.1145/320986.320997) | early software transcription of hand-sent Morse, same year as Gold; timing statistics |
| J. J. Spilker, D. D. Luby, *Experiments in Adaptive Estimation of Unknown Binary Waveforms*, IEEE Trans. Aerospace and Electronic Systems AES-3(1):71–82, 1967 | IEEE | adaptive estimation of an unknown on/off waveform with unknown timing in noise — close to v2's front-end problem (cites Gold) |
| G. A. Miller, E. A. Friedman, *The reconstruction of mutilated English texts*, Information and Control 1, 1957 | Elsevier | redundancy of language as a decoding aid (cited by Gold) |
| W. Li, K. Wang, *Research on Automatic Decoding of Morse Code Based on Deep Learning*, ICICAS 2019, pp. 488–491 | [IEEE](https://ieeexplore.ieee.org/document/9051374/) | short neural decoder (cites Gold) |
| *Machine Recognition of Hand-Sent Morse Code Using the PDP-12 Computer* (Guenther), 1973 | free — [archive.org DTIC_AD0786492](https://archive.org/details/DTIC_AD0786492), [digitised](https://github.com/alanpich/Morse-Code-Recognition) | decision-algorithm comparison, history |
| *Machine Recognition of Hand-Sent Morse Code Using the M6800 Microcomputer* | [UNT Digital Library](https://digital.library.unt.edu/ark:/67531/metadc1393753/) | microcomputer follow-up |
| C. E. Hagger, *Some algorithms for the decoding of morse code*, MPhil, Univ. of Surrey 1979 | free — [Surrey Open Research](https://openresearch.surrey.ac.uk/esploro/outputs/doctoral/Some-algorithms-for-the-decoding-of/99515772402346) | mark/space parameter estimation, merging short marks/spaces, step-change (speed-jump) detection, key-type discrimination, measured on real traffic |
| J. B. Tong, *Computer-based multi-channel morse code decoding*, UNB 1990 | [UNB](https://unbscholar.lib.unb.ca/items/ed07f8fb-45c4-44e0-8820-47599ceb46b7/full) (UNB only) | early multi-channel decoder |
| McElwain & Evens, *The degarbler — a program for correcting machine-read Morse code*, Information and Control, 1962 | free (Elsevier open archive) — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0019995862906575) | text-level correction |
| G. T. Toussaint, *The use of context in pattern recognition*, Pattern Recognition 10(3):189, 1978 | Elsevier | survey of contextual decoding; cites MAUDE and the Degarbler |
| E. M. Riseman, A. R. Hanson, *A Contextual Postprocessing System for Error Correction Using Binary n-Grams*, IEEE Trans. Computers C-23(5):480–493, 1974 | IEEE | character n-gram error correction — the classical form of text priors as tie-breakers (cites Gold) |
| C.-H. Shih, C.-H. Luo, *A Morse-coded recognition system with LMS and matching algorithms for persons with disabilities*, Int. J. Med. Inform. 44, 1997 | paywalled | adaptive speed tracking for unstable keying |
| Wang et al., *Automatic Morse Code Recognition under Low SNR*, MECAE 2018 | free — [Atlantis](https://www.atlantis-press.com/article/25893679.pdf) | weak-signal front end |
| X. Wang et al., *A Robust Real-Time Automatic Recognition Prototype for Maritime Optical Morse-Based Communication Employing Modified Clustering Algorithm*, Applied Sciences 10(4):1227, 2020 | free — [MDPI](https://www.mdpi.com/2076-3417/10/4/1227) | robust duration clustering |
| *MorseNet: A Unified Neural Network for Morse Detection and Recognition in Spectrogram*, 2020; *DeepMorse*, 2019; *Detection and recognition … for Morse signal in wide-band wireless spectrum*, 2022; *YFDM: YOLO for detecting Morse code*, 2023 | [ResearchGate](https://www.researchgate.net/publication/344064119_MorseNet_A_Unified_Neural_Network_for_Morse_Detection_and_Recognition_in_Spectrogram), [ResearchGate](https://www.researchgate.net/publication/333793763_DeepMorse_A_Deep_Convolutional_Learning_Method_for_Blind_Morse_Signal_Detection_in_Wideband_Wireless_Spectrum), [ResearchGate](https://www.researchgate.net/publication/363794531_Detection_and_recognition_based_on_machine_learning_and_deep_learning_for_Morse_signal_in_wide-band_wireless_spectrum), [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10667528/) | finding CW signals in a wideband spectrum |
| P. Smith N4ZR, *CW Skimmer One Year Later*, NCJ Jul/Aug 2009 | free — [NCJ](https://www.ncjweb.com/features/julaug09feat.pdf) | 2008 WPX recordings as benchmark; "aggressive"/"paranoid" validation cut bad spots by > 95 % |
| *Analysing the RBN* | free — [wiki](https://wiki.dxcluster.org/wiki/Analysing_the_RBN) | how busted spots arise |

### Duration models, online decoding, speed tracking

| Work | Access | Relevance |
|---|---|---|
| S.-Z. Yu, H. Kobayashi, *An efficient forward–backward algorithm for an explicit-duration hidden Markov model*, IEEE SPL 10(1), 2003 | [IEEE](https://ieeexplore.ieee.org/document/1172820) | per-character posteriors on v2's lattice |
| M. Ostendorf, V. Digalakis, O. Kimball, *From HMMs to segment models*, IEEE TSAP 4(5), 1996 | IEEE | segment-level observation models |
| S. Chiappa, *Explicit-Duration Markov Switching Models* | free — [arXiv:1909.05800](https://arxiv.org/abs/1909.05800) | review of the model family |
| M. Dewar, C. Wiggins, F. Wood, *Inference in HMMs with explicit state duration distributions*, 2012 | free — [arXiv:1203.0038](https://arxiv.org/abs/1203.0038) | sampling inference (lower priority) |
| D. L. Neuhoff, *The Viterbi Algorithm as an Aid in Text Recognition*, IEEE Trans. IT-21(2), March 1975 | IEEE | Viterbi with language statistics for correcting recognised text — basis for character/word/callsign priors (cited by Bell 1977) |
| D. Clements, B. D. O. Anderson, *A Nonlinear Fixed-Lag Smoother for Finite-State Markov Processes*, IEEE Trans. IT-21, July 1975 | IEEE | fixed-lag smoothing — the probabilistic counterpart of v2's fixed-lag commit (cited by Bell 1977) |
| R. Šrámek, B. Brejová, T. Vinař, *On-line Viterbi algorithm and its relationship to random walks*, 2007 | free — [arXiv:0704.0062](https://arxiv.org/abs/0704.0062) | commit at survivor coalescence instead of a fixed lag |
| R. P. Adams, D. J. C. MacKay, *Bayesian Online Changepoint Detection*, 2007 | free — [PDF](https://www.cs.princeton.edu/~rpa/pubs/adams2007changepoint.pdf) | online segment (run-length) posteriors |
| R. Raheli, A. Polydoros, C.-K. Tzou, *Per-survivor processing*, IEEE Trans. Commun., 1995 | IEEE | amplitude/phase/speed estimated per survivor path |
| H. Blom, Y. Bar-Shalom, *The interacting multiple model algorithm for systems with Markovian switching coefficients*, IEEE TAC 33(8), 1988 | IEEE | theory for a speed bank |
| A. T. Cemgil, P. Desain, B. Kappen, *Rhythm Quantization for Transcription*, Computer Music Journal 24(2), 2000 | free — [preprint](https://www.mcg.uva.nl/mmm-2003/papers/cdk-2/cdk-2.pdf) | Bayesian classification of performed durations under tempo drift (cf. dit/dah/gap under a drifting fist) |
| A. T. Cemgil, B. Kappen, *Monte Carlo methods for tempo tracking and rhythm quantization*, JAIR 18, 2003 | free — [JAIR](https://jair.org/index.php/jair/article/download/10322/24658/19036) | tempo tracking as filtering |
| C. Raphael, *A hybrid graphical model for rhythmic parsing*, Artificial Intelligence 137, 2002 | free (UAI 2001 version) — [arXiv:1301.2306](https://arxiv.org/abs/1301.2306) | discrete rhythm with continuous tempo |
| N. Whiteley, A. T. Cemgil, S. Godsill, *Bayesian modelling of temporal structure in musical audio*, ISMIR 2006 | free — [PDF](https://archives.ismir.net/ismir2006/paper/000044.pdf) | tempo inside the hidden state ("bar pointer") |
| F. Krebs, S. Böck, G. Widmer, *An efficient state-space model for joint tempo and meter tracking*, ISMIR 2015 | free — [PDF](http://ismir2015.uma.es/articles/239_Paper.pdf) | cheap tempo state spaces — the cost of speed-in-state; successor: [arXiv:2111.00704](https://arxiv.org/abs/2111.00704) |

### Signal processing, detection, channel

| Work | Access | Relevance |
|---|---|---|
| C. C. Watterson, J. R. Juroshek, W. D. Bensema, *Experimental confirmation of an HF channel model*, IEEE Trans. Commun. Tech. COM-18, 1970 | free — [archive.org DTIC_AD0699486](https://archive.org/details/DTIC_AD0699486) | fading model for benchmarks |
| R. Martin, *Noise power spectral density estimation based on optimal smoothing and minimum statistics*, IEEE TSAP 9(5), 2001 | IEEE | unbiased noise-floor estimation |
| Non-coherent OOK detection thresholds in fading, e.g. [arXiv:1911.10105](https://arxiv.org/abs/1911.10105); S. Kay, *Fundamentals of Statistical Signal Processing, Vol. II: Detection Theory* | free / book | calibrated mark/space evidence |
| F. Auger, P. Flandrin, *Improving the readability of time-frequency and time-scale representations by the reassignment method*, IEEE TSP 43(5), 1995 | free — [PDF](https://perso.ens-lyon.fr/patrick.flandrin/IEEE_SP1995.pdf) | sharper waterfall and tone-frequency estimates |
| D. J. Nelson, *Cross-spectral methods for processing speech*, JASA 110(5), 2001 | [library](https://sonicfield.org/library/cross-spectral-methods-for-processing-speech) | STFT surface re-mapping from phase derivatives (possibly the method behind Rocky's "Super Resolution" — unconfirmed) |
| R. Perez-Pueyo et al., *Morphology-based automated baseline removal for Raman spectra*, Applied Spectroscopy 64, 2010; top-hat baseline subtraction, [arXiv:1603.07082](https://arxiv.org/abs/1603.07082) | paywalled / free | morphological-opening background estimate, as in Rocky's key-click filter |
| S. Dey, K. M. Chugg, P. A. Beerel, *Morse Code Datasets for Machine Learning*, 2018 | free — [arXiv:1807.04239](https://arxiv.org/abs/1807.04239) | dataset generation |

## References

- E. L. Bell, *Optimal Bayesian estimation of the state of a probabilistically mapped memory-conditional Markov process with application to manual Morse decoding*, NPS 1977 — [Calhoun](https://calhoun.nps.edu/entities/publication/c2ec2718-1416-4c5c-967a-7ee5d75171ad), [DTIC ADA046503](https://apps.dtic.mil/sti/pdfs/ADA046503.pdf); related NPS work: [Processing of the manual Morse signal using optimal linear filtering, smoothing and decoding](https://calhoun.nps.edu/entities/publication/f0209848-4f9d-4ffe-967e-8429ad6ca534)
- D. L. Mills, *Real-Time Recognition of Manual Morse Telegraphy Using Nonlinear Estimation and Viterbi Decoding*, Univ. of Maryland TR-554, July 1977 — [DTIC ADA051001](https://apps.dtic.mil/sti/pdfs/ADA051001.pdf)
- B. Gold, *Machine recognition of hand-sent Morse code*, IRE Trans. IT 5(1):17–24, 1959 — [ETHW](https://ethw.org/Bernard_Gold)
- AG1LE: [ag1le/morse-wip](https://github.com/ag1le/morse-wip), [Towards Bayesian Morse Decoder](http://ag1le.blogspot.com/2013/01/towards-bayesian-morse-decoder.html), [New Morse Decoder Part 1](http://ag1le.blogspot.com/2013/09/new-morse-decoder-part-1.html), [Part 2](http://ag1le.blogspot.com/2013/12/new-morse-decoder-part-2.html), [Part 4](https://ag1le.blogspot.com/2014/06/new-morse-decoder-part-4.html); [la1k/cwhorse](https://github.com/la1k/cwhorse)
- RSCW: [overview](https://pa3fwm.nl/software/rscw/), [algorithm](https://pa3fwm.nl/software/rscw/algorithm.html); PA3FWM, [Timing of Morse code](https://pa3fwm.nl/technotes/tn31-morse-timing.html)
- M. J. Johnson, A. Willsky, *The Hierarchical Dirichlet Process Hidden Semi-Markov Model*, UAI 2010 — [arXiv:1203.3485](https://arxiv.org/abs/1203.3485)
- S.-Z. Yu, *Hidden semi-Markov models*, Artificial Intelligence 174 (2010) — [PDF](https://www.cs.ubc.ca/~murphyk/Teaching/CS540-Spring10/projects/Yu-hsmm09.pdf); *Hidden Semi-Markov Models: Theory, Algorithms and Applications*, Elsevier 2015 — [publisher](https://shop.elsevier.com/books/hidden-semi-markov-models/yu/978-0-12-802767-7); [Inference in HMMs with explicit state duration distributions](https://arxiv.org/pdf/1203.0038)
- R. Killick, P. Fearnhead, I. Eckley, *Optimal detection of changepoints with a linear computational cost* (PELT), 2012 — [ar5iv](https://ar5iv.org/html/1101.1438)
- G. D. Forney, *The Viterbi Algorithm*, Proc. IEEE 61:268–278, 1973
- S. Kay, *A fast and accurate single frequency estimator*, IEEE Trans. ASSP 37(12), 1989 — [URI](https://digitalcommons.uri.edu/ele_facpubs/1387)
- Wang Ya-qi, Sun Zhong-hua, Jia Ke-bin, *Research on Automatic Decoding Algorithm of Morse Telegraph*, J. Signal Processing 33(11), 2017 — [link](https://signal.ejournal.org.cn/en/article/doi/10.16798/j.issn.1003-0530.2017.11.006)
- fldigi [`cw.cxx`](https://github.com/w1hkj/fldigi/blob/master/src/cw_rtty/cw.cxx); [ggmorse](https://github.com/ggerganov/ggmorse); [DeepFist](https://github.com/n9bc/DeepFist); [deepmorse-decoder](https://github.com/ag1le/deepmorse-decoder)
- VE3NEA: [CW Skimmer](https://dxatlas.com/CwSkimmer/), [CW Skimmer manual](https://dxatlas.com/CwSkimmer/Files/CwSkimmer.pdf), [Morse Expert](https://ve3nea.github.io/MorseExpert/), [Gritty](https://www.dxatlas.com/Gritty), [Rocky](https://dxatlas.com/Rocky/Advanced.asp), [VE3NEA/DeepCW](https://github.com/VE3NEA/DeepCW), [Wikipedia: CW Skimmer](https://en.wikipedia.org/wiki/CW_Skimmer)
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, CUP 2003 — [free PDF](http://www.inference.org.uk/itprnn/book.pdf)
- S. Dey, K. M. Chugg, P. A. Beerel, *Morse Code Datasets for Machine Learning*, 2018 — [arXiv:1807.04239](https://arxiv.org/abs/1807.04239); AG1LE Morse Learning Machine — [ARRL news](https://www.arrl.org/news/morse-learning-machine-challenge-catching-on-with-hams)
- skimmer-for-linux: [repo](https://github.com/OK1BR/skimmer-for-linux), [v0.5.0](https://github.com/OK1BR/skimmer-for-linux/releases/tag/v0.5.0), [issue #5 (DeepCW)](https://github.com/OK1BR/skimmer-for-linux/issues/5), [ok1hra fork](https://github.com/ok1hra/skimmer-for-linux); author: [X](https://x.com/ok1br), [LinkedIn](https://www.linkedin.com/in/richard-fakenberg/recent-activity/all/)
- Companion report: `nn-cw-decoders-denoisers.md` (e04 DeepCW, VE3NEA DeepCW, AG1LE, ggmorse, HamNoise)
