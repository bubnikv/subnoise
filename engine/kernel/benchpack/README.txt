dcws benchmark pack: the speed of a streaming CW decoder kernel on this machine, and a check that it computes
the same outputs as the reference machine.

Run:   sh run.sh            (about 2-10 minutes; QUICK=1 sh run.sh for one model)
Needs: a C compiler. Debian / Raspberry Pi OS: sudo apt install gcc. Android: Termux, then pkg install clang.
Then:  send back report.txt (it names the CPU and OS, not the machine or its owner).

What it does: builds dcwsbench three times (this CPU's SIMD: AVX2 on x86, NEON on ARM; the compiler's default target:
SSE2 on any x86-64 PC; portable C), runs about
8 minutes of simulated CW audio (3-bin magnitude streams) through each model, one channel at a time and 16
channels per call, 5 times, on one thread; then one copy per CPU at once (all cores busy, as a skimmer). Reported per second of audio on one channel ("channel-second"):
- cpu_ms_per_chs: CPU time (minimum and median); channels_per_core = how many channels one core decodes live;
- last/first: above ~1.1 the CPU slowed down during the run (heat or power saving): cool it and run again;
- Mcycles / Minstr: hardware counters where the system allows them (often not on Android or Raspberry Pi OS);
- parity: PASS when the outputs match the reference (log-probabilities within 0.02, the most likely class
  differing in at most 0.1 % of frames).
Models d64 / d96 / d128 are random weights in the decoder's shapes (cost does not depend on the values).
Before and after it prints CPU frequencies and temperatures where readable. Close other programs first.
