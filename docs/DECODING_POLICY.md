# Language model and callsign prior: where they belong

Status 2026-12-24, from the discussion with the user. Nothing here is implemented yet.

## Why the language model does not belong inside the conformer

1. **It becomes hallucination.** A network that learned "after 5NN comes a zone" fills in the expected text
   exactly when the signal is weak or absent: more false text and busted calls. morseformer shows it: its prose LM
   hurt amateur text (it turned fusion off), and it prints false text in 95 % of noise segments.
2. **Baked in, it cannot be tuned or switched off.** Annotation (the teacher) needs no LM at all; rare calls need a
   weak one; each contest needs its own grammar. Inside the network that means retraining; in the beam search it
   is a weight or a file.
3. **Wrong place for the context.** The network sees a 6-12 s window, about one call. The useful context (the
   whole QSO, both stations, earlier overs, how often a call repeats, the call database) is visible to a beam
   search over stitched output and to the spotter downstream.
4. **Capacity.** The narrow model has 0.2 M parameters; spend them on acoustics. A call list or n-gram table is
   cheap and can be updated weekly without retraining.
5. **Measurability.** Kept separate, acoustics and prior can be measured apart, and the networks stay comparable
   with DeepCW v2 narrow under equal conditions.

What the network should learn from its training text: Morse acoustics and segmentation, on broad text, with
callsigns drawn **evenly over the valid call structure** (ITU prefix shapes, digit, suffix lengths, portable and
special-event forms). It inevitably learns a weak character statistic of its training text; keep that broad.
Exchange structure in training text: moderately, with plenty of deviations (a model that always expects `5NN 14`
after a call hallucinates it in noise).

## Decode time: two separate priors in a CTC prefix beam search

- **(a) Structure grammar, even over all calls**: valid call shapes, report/exchange formats, CQ/TEST/TU/AGN/?.
  Removes impossible strings without favouring anyone. Safe.
- **(b) Popularity prior** (calls seen in logs / spots): at most weak, and never silent: if it would change a call,
  output the acoustic reading flagged low-confidence (as CW Skimmer's question-mark spots).
- **Rare calls:** a strong rare signal wins on acoustics anyway; a weak rare signal cannot be decoded reliably
  either way, and "not spotted" beats "spotted as a common wrong call". This is why (b) stays weak.
- **Annotation (teacher): no language model at all.**
- Score: log P_ctc + λ log P_LM + β·length; λ per use.

## Sources, and what not to use

- **CQ WW CW public logs** (`/mnt/data/subnoise/contest-logs`, ~21k downloaded): Cabrillo files submitted after
  the contest, one line per QSO (frequency, mode, UTC, own call, sent RST + zone, worked call, received RST + zone).
  They are the operators' confirmed records, **not decodes**. Errors exist (busted calls, wrong zones, roughly 1-3 %
  of lines; the published files are uncorrected), but a call in many independent logs of one year (≥ 3) is almost
  surely real and a bust usually appears once; zone vs country is a deterministic check. So a **consensus call
  list** (like the super check partial list CW Skimmer uses) is high quality and needs no decoder.
- The logs say **nothing about on-air phraseology** (CQ TEST, repeats, TU, AGN, partial calls). A text LM from logs
  would need invented templates: risky.
- **Never build the LM from decodes** (OK1HRA decoder output, RBN spots) without strong agreement filtering: it
  bakes in the decoder's errors and confirms its own mistakes. On-air text only from reviewed transcripts
  (cw-morse1 train split; split by recording, no leakage into test).
- Contest specificity: CQ WW grammar fits CQ WW; WPX (serials), ARRL DX (state/power), QSO parties and ragchews
  differ, and cw-morse1 mixes them.
- **Contamination:** the logs contain the callsigns of the test clips; a call prior must come from years before
  each test recording. Over-correction (a correct rare call turned into a common one) is measured as busts vs
  corrections, as RBN scoring does.

## Order

Parked behind the false-text work (docs/FALSE_TEXT.md), run15_edge and the station-change head
(docs/STATION_CHANGE.md). First experiment then: (a) only, plus a weak (b) from multi-log consensus in years before
each test recording, applied to call-shaped tokens; measured on the cw-morse1 test split (busts vs corrections) and
the false-text set.

## morsedesk lessons (evaluated, not integrated)

manh2303code/morsedesk v0.7.0 (commit 3e11ae4, code declared proprietary): a 1.1 M bidirectional GRU outputting
Morse patterns (`.-`, `-...`) at 200 frames/s from 11 hand-made features (AGC envelope around the detected tone,
its derivative, 9 spectrum bins), then a beam search with 6-gram character LMs (EN/RU/KK, numpy files, no pickle,
built from Project Gutenberg, Tatoeba, KazNERD and generated radiograms: prose). Its metadata reports 28 % symbol
error on its validation set; it needs noise added to clean audio (trained −6..25 dB); its own notes say 30 s of
white noise decodes as "WE ARE", and its silent-window gate costs 3.6 CER points so is on only in live mode. Not
ported: not promising as a decoder, ~1,500 lines of pipeline, proprietary. Lessons: LM decoding helps but must be
domain-specific (prose LMs hurt, as morseformer also found); pad window edges with noise at the right level (our
zero-lead finding); a key-click/impulse detector that prints nothing; pattern outputs only matter for other
alphabets.
