# Grammar-aware CTC beam search (design, 1 Jan 2027)

Decisions (user, 1 Jan 2027): M1 skimmer first (M2 names / QTH / reports and a joint grammar later); the grammar acts
on word boundaries only (letter choices within a margin later); a per-track memory of recent calls; dictionaries as
weak priors inside the beam; at most ~1 word of extra text delay (a longer delay tested later for recall); corpus =
e04's confident words from OK1HRA's datalog + contest logs + N1MM call histories + club rosters (all local); M3
annotation keeps no grammar and no dictionary (docs/DECODING_POLICY.md); built in C from the start (libdcwt's stage,
every platform); adopted on skimmer replays (stations found at <= +10 % bad spots per hour, contest and off-contest,
rc1 and e04) with false text on noise not rising; budget: steps 1-3.

## What it changes

Today (dcwt.c, subnoise/stream_text.py): dilated posteriors, greedy CTC per frame, a word ends on the model's space
class or on a gap rule (a blank run >= word_gap_s, or >= silence_s of key-up frames), optional word gate. Errors left
on real air: word spaces are about half of the character errors; the replays' misses include glued calls
("CQOK1ABC", "OK1ABCTEST"), torn calls ("OK1 ABC", Dan's 172 of 246 cut busts had the missing piece as the next word)
and one weak character. Dan measured that the gap length alone cannot tell a cut call from a word space.

The beam keeps the readings the greedy decoder throws away — above all "space here or not" where the space class is
not certain — and lets a word-level score choose. A gap-rule boundary stays a hard boundary (it is acoustic
silence); the grammar acts only where the network's own space probability leaves room.

## The search

CTC prefix beam search over the dilated log-probabilities (as today's greedy input), beam B (16), per channel,
streaming. A hypothesis = committed prefix + open word + CTC state (ends in blank / in a character). Score =
log P_ctc + lambda_w · sum over closed words of log G(word | context) (+ lambda_b per word boundary, a length term).
- Word close: the space class, a gap-rule boundary (forced for every hypothesis), or the stream end.
- G (the word grammar), step 1 = classes only: CALL (call shape, optionally a dictionary tier), PROC (CQ, TEST, DE,
  QRZ, TU, K, KN, BK, R, RR, AR, SK, UP, 73, GL, ...), REPORT (5NN, 599, ...), NUM, WORD (other corpus words),
  NONWORD (none of these: "CQOK1ABC", "OK1ABCTEST", "UA0AXXTEST"); a class bigram (PROC -> CALL, CALL -> REPORT, ...).
  It never prefers one call over another by spelling in step 1 (letters are the acoustics' business: decision 2a).
- Memory (decision 3a): per frequency track, the calls closed in the last few minutes. A hypothesis whose closed word
  equals a remembered call gets + mu, only among hypotheses within the margin (see below).
- Dictionaries (4a): tier A (MASTER.SCP / SCP.DB annual rate), B (Club Log), C (heard on the band lately): + small
  graded log-priors for a CALL word, inside the margin only.
- Margin: priors (memory, dictionary) can reorder only hypotheses whose acoustic score is within delta nats of the
  best (Dan's call reader wins by 2 nats; here the guard runs the other way: no prior can override > delta nats of
  acoustics). The class grammar's NONWORD penalty is the only term outside the margin, and it is small.
- Commit (5a): the beam's common prefix leaves at once; if the hypotheses disagree longer than ~1 word (or ~2 s), the
  best is committed (the delay bound). 5b (a longer bound) is tested later for recall.
- Output: as dcwt (text, events, word gate applied to committed words).

Cost: B x (42 classes) per frame at 33 frames/s, plus a word score at each close: ~10^5 simple ops per channel-second,
small against the network (~10^7 MAC). Memory ~B x word length per channel.

## Corpus and grammar tables (step 2)

Words and word sequences from e04's confident words in OK1HRA's datalog (376 hours, Dec 2026; only words whose
characters all have posterior >= 0.9, no junction doubts), the CQ WW public logs (calls, zones), N1MM call history
files (exchanges per contest, call -> name) and the SKCC / CWops rosters (names, towns). The grammar table (class
vocabulary, class bigram, optionally a word n-gram for M2) is derived locally and never committed (its sources carry
other people's terms and personal data); the builder script is committed.

## Evaluation (pre-registered: runs/skimmer/grammar_preregistered.txt)

1. Synthetic band (saved posteriors of rc1 and e04 on the 24 pieces): greedy vs beam vs beam + grammar vs beam +
   grammar + memory (+ dictionaries); weights fitted on odd seeds, scored on even seeds; found / false / busts, and
   the glued / torn counts.
2. Real air: the replays' posteriors (s5 saves rc1 / mr96; the 43 earlier slices re-decoded with --save-post),
   the same arms, the spot policy unchanged (P0) and with P1; contest and off-contest.
3. False text on noise (eval_falsetext real noise beds): the beam must not add call-shaped strings.
Adoption: the rule in 9a above, fixed weights from step 1's tuning half.
