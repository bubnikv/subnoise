#!/bin/sh
# A/B of two kernel builds on the real-air set: interleaved runs (cycles are the metric), then output parity.
#   engine/kernel/bench/ab.sh e04|stream <libA> <libB> <blob> [kbench args...]
set -eu
MODE=$1; A=$2; B=$3; BLOB=$4; shift 4
D=${KBENCH_DATA:-/mnt/data/subnoise/derived/kbench}
K=$(dirname "$0")/../build/kbench
# P-cores only (i5-13400: CPUs 0-11): the hybrid CPU counts cycles / instructions on the P-core PMU only
PIN=${KBENCH_CPUS:-0-11}
DATA=$D/mags.bin; [ "$MODE" = e04 ] && DATA=$D/tiles.bin
T=$(mktemp -d)
for i in 1 2; do
  nice -n 19 taskset -c "$PIN" "$K" "$MODE" "$A" "$BLOB" "$DATA" --reps 2 --out "$T/a.bin" "$@" | sed "s|^|A |"
  nice -n 19 taskset -c "$PIN" "$K" "$MODE" "$B" "$BLOB" "$DATA" --reps 2 --out "$T/b.bin" "$@" | sed "s|^|B |"
done
/home/bubnik/venv_pytorch/bin/python -I - "$T/a.bin" "$T/b.bin" <<'PY'
import sys, numpy as np
a, b = (np.fromfile(p, np.float32) for p in sys.argv[1:3])
n = a.size // 43
la, lb = a[:42 * n].reshape(n, 42), b[:42 * n].reshape(n, 42)
ka, kb = a[42 * n:], b[42 * n:]
print(f"parity over {n} frames: max |dlogp| {np.abs(la - lb).max():.2e}, argmax agree "
      f"{100 * np.mean(la.argmax(1) == lb.argmax(1)):.4f} %, max |dkey| {np.abs(ka - kb).max():.2e}")
PY
rm -rf "$T"
