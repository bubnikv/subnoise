# CW-decoding passages from SDRIAK's fork surveys

Taken out of SDRIAK's `doc/research/forks/` on 2026-12-22, when CW decoding moved to this project (see
`../../README.md`). The rest of each survey stays in SDRIAK; these are its CW-decoding parts, verbatim. Links in them
are relative to `doc/research/forks/`; the one to `nn-cw-decoders-denoisers.md` resolves in this copy.

## LDighera/SDRPlusPlus (`ldighera.md`)

From "Development style", what is good:

- The Morse module is split into a UI-free `morse_decoder_core.{h,cpp}` plus a thin
  `main.cpp`. That is better factoring than most upstream decoder modules.

From "Development style", what makes it unmaintainable, item 3:

3. **No tests. Anywhere.** `codex-article/scripts/30-smoke-test.sh` is an install smoke
   test, not a test suite. The Goertzel CW core and the SSTV core are pure, side-effect-free
   logic — exactly the code that is trivially unit-testable, and isn't.

From "Worth taking":

### 8. Morse (CW) decoder module — 1,180 lines
`decoder_modules/morse_decoder/`. Goertzel power at the tone frequency compared against two
symmetric side bands, smoothed ratio with Schmitt hysteresis, adaptive noise floor, auto-WPM
estimation from observed element lengths, full punctuation table including `<SK>`. UI-free
core (`morse_decoder_core.{h,cpp}`) with a thin ImGui `main.cpp` that follows the selected
VFO's audio stream.

This is the best-structured new module in the fork and the most on-target for us. It is a
*classical* DSP decoder, so it is complementary to — not competing with — the NN decoder in
[nn-cw-decoders-denoisers.md](../nn-cw-decoders-denoisers.md): cheap, deterministic, no
model to ship. It has no tests, but the core is testable exactly as written. Note the
`Author: "OpenAI Codex"` attribution would need sorting out before merging.

## lzh173/sdriak-zh (`zh.md`)

From "State of the fork":

* **It tracks us.** `master` last merged our tree at `14c7f176`
  (2026-11-17, the cw_engine port, PR #3), and is 59 commits ahead and 46
  behind. Unlike jp, it merges our work regularly
  (`c4fab0b9`, `1e7e7ede`, `eca8b40e`), so its code is written against our
  current APIs: scoped config transactions, the post-split resampler, the

From the list of its commits:

* **`2e4ef5a7`** dropped the `CW_ENGINE` entries while our CMakeLists
  listed `decoder_modules/cw_engine` before the directory was public. It
  is resolved upstream since `14c7f176`, which zh has merged.
