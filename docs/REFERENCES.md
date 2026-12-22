# Reference sources

Git submodules under `ref/`, pinned to the commits that were reviewed. The in-depth
review is in [REVIEW.md](REVIEW.md).

Fetch them with `git submodule update --init --depth 1`. Treat them as reference
material: read, don't import. Our code takes ideas and constants, not source files,
because the licences differ (MIT, MPL-2.0, GPL-3.0).

| Path | Upstream | Reviewed commit | Date | Licence | Role for subnoise |
|---|---|---|---|---|---|
| `ref/deepcw-engine` | https://github.com/e04/deepcw-engine | `a0ec852` | 2026-12-14 | MIT | CW models (narrow 199 k, wide 3.6 M), metadata, stitcher; **our narrow model is a verified replica** |
| `ref/web-deep-cw-decoder` | https://github.com/e04/web-deep-cw-decoder | `9029702` | 2026-12-14 | MIT | Browser app: skimmer peak tracking, pile-up decoding, streaming |
| `ref/DeepRTTY` | https://github.com/e04/DeepRTTY | `9cc243b` | 2026-12-12 | MIT (benchmark vendors GPL/LGPL) | RTTY model (conformer + RoPE), streaming merger, reproducible benchmark against fldigi, minimodem and MMTTY |
| `ref/HamNoise` | https://github.com/e04/HamNoise | `dba16b8` | 2026-12-09 | MIT | DNN denoiser (WASM; network source not published): interface reference |
| `ref/web-am-radio-sound-simulator` | https://github.com/e04/web-am-radio-sound-simulator | `28f9512` | 2026-10-17 | MIT | Perceptual AM channel and receiver simulator; static click/crash model |
| `ref/MorseRunner` | https://github.com/VE3NEA/MorseRunner | `218a1ab` | 2025-09-17 | MPL-2.0 | Contest pile-up simulator: scenarios, QSB/QRN/QRM, keying edges |
| `ref/pathsim` | https://github.com/bubnikv/pathsim | `b5fa9ae` | 2025-01-03 | GPL-3.0 | Watterson simulator; **4 known bugs, see REVIEW §5** (open PRs 3, 5, 6, 7) |
| `ref/VE3NEA-DeepCW` | https://github.com/VE3NEA/DeepCW | `2c8fdac` | 2024-10-27 | MIT | CNN+LSTM CW decoder; keying statistics, real-traffic text statistics, theoretical CER bound |
| `ref/escher-vocoder` | https://github.com/ibelinp/escher-vocoder | `45ff7e8` | 2026-12-21 | MIT | VHF neural vocoder; portable SIMD C engine, radio impairments |
| `ref/escher-vocoder-demo` | https://github.com/ibelinp/escher-vocoder-demo | `a93b3c7` | 2026-12-20 | none | Demo page and audio only |
| `ref/mondrian-vocoder` | https://github.com/ibelinp/mondrian-vocoder | `5111f42` | 2026-12-20 | MIT | HF neural vocoder; causal ConvNeXt C engine, HF chansim |
| `ref/mondrian-vocoder-demo` | https://github.com/ibelinp/mondrian-vocoder-demo | `447692c` | 2026-12-20 | none | Demo page and audio only |
| `ref/libms110d` | https://github.com/ibelinp/libms110d | `bdc2be0` | 2026-12-19 | MIT | MIL-STD-188-110D modem (no DNN); clean Watterson reference, evidence-ladder methodology |

Full commit hashes are recorded by git (`git submodule status`).
