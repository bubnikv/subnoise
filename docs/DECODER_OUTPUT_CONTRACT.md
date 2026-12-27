# Decoder output contract (draft 2026-12-27, for review)

What a streaming CW decoder channel (dcws kernel + dcwt text decoder) receives and what it gives back, including the
rules agreed on 27 Dec for characters at the stream's edges and for prosigns. Status per item at the end.

## 1. Stream lifecycle (IonoSpotter side)

1. **Open** a channel when the signal detector fires, and push a **pre-roll** first: the line's 3-bin magnitudes
   from a look-ahead buffer kept ahead of the detector, ideally 2-3 s, at least 1 s (it also settles the running
   normalisation's level estimate, ~1 s). The first mark then arrives after noise.
2. **Push** frames every tick (any block size gives the same output; batch the due channels of a band into one
   `dcws_push_multi`).
3. **Flush** only after the hangover's trailing noise (>= a word space at the slowest speed of interest), then
   close.
4. Pre-roll and hangover are expected but **not relied on**: the decoder itself handles audio that starts or ends
   inside or right at a transmission (section 2).

## 2. Characters at the stream's edges (agreed rule)

Silence between the stream edge and the nearest mark, in the sender's dits (1.2 / WPM s):

| silence | the edge character | its word |
|---|---|---|
| < 2 dits, or the stream starts / ends inside a character | **not decoded** (it may be the rest of a cut character) | marked truncated |
| 2-5 dits (a character space) | decoded | **marked truncated** (the word may have begun / ended outside) |
| >= 5 dits (a word space) | decoded | complete |

The same at the end of the stream. The model learns the rule (simulator `trunc_rule`, word-completeness head); the
text decoder reads the head over the first / last word's frames.

## 3. Text output

- Characters of the 42-class alphabet: `A-Z 0-9 , . / ?` and space.
- **Truncated word:** `~` before a word truncated at its start, after a word truncated at its end, e.g.
  `~7UM UR 5NN`, `TU 73 OK1IA~`. A skimmer never spots a call from a word carrying `~`.
- **Prosigns:** a character pair sent run together (no letter gap) is printed as a tag: `<AR>` `<BT>` `<SK>` `<KN>`
  `<BK>` `<AS>` `<SN>` `<HH>` (the model decodes the letters, its run-together head marks the junction). A pair sent
  with a normal letter gap stays two letters (`AR`). A run-together pair that is no standard prosign is printed as
  `<XY>` too (sloppy keying made visible).
- Word spaces as the model decodes them; the existing word gate (0.5 + 3 s) may suppress low-confidence words.

## 4. Word events (for IonoSpotter's word path, decode_cw_v4.c)

One record per closed word, in order:

| field | meaning |
|---|---|
| text | the word as in section 3, without `~` |
| first_frame, last_frame | output frames (30 ms) of its first / last character |
| conf_mean, conf_min | mean / minimum character posterior (dilated, as the word gate) |
| truncated_start, truncated_end | the word-completeness head (section 2), only for the stream's first / last word |
| joins | the positions inside the word that were run together (prosigns: `<AR>` = A + R joined) |
| printed | whether the word gate printed it (suppressed words are reported too) |

Over breaks follow from consecutive events (the next word's first_frame). API: `dcwt_events(state, &n)` after each
`dcwt_push` / `dcwt_push_aux` / `dcwt_flush` (the words decided in that call), available on the word path (a word
gate or the auxiliary heads on); Python reference `StreamText.take_events()`.

## 5. Status (27 Dec)

| item | state |
|---|---|
| edge rule in training (simulator `trunc_rule`, `--trunc-prob`, head `--aux-trunc`) | built, tested; pilot q7_m1b_trunc Monday ~04:35-07:05 |
| prosigns in training (simulator symbols, `--prosign-prob`, head `--aux-join`; real cw-morse1 tags as letter pairs) | built, tested; pilot q7_m1b_trunc_join Monday ~07:05-09:35 |
| kernel output of the new heads | done (27 Dec): blob n_aux 4 (key-down, truncated start / end, run together), `dcws_push_multi_aux` / `dcws_flush_multi_aux`; PyTorch parity on AVX2, SSE2, portable C |
| text decoder: `~` and `<XY>` from the heads | done (27 Dec): `dcwt_push_aux` and its reference `StreamText.push(..., aux)`; identical text (randomized parity, gated and not, chunked) |
| word events (section 4) | done (27 Dec): `dcwt_events`, reference `take_events()`; identical events (randomized parity) |
| IonoSpotter: pre-roll from a look-ahead buffer, flush after the hangover | IonoSpotter side (decode_cw_v2.c already keeps a ~2 s pre-roll ring) |
