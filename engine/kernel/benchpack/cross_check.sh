#!/bin/sh
# ARM parity of the streaming kernel on an x86 host: cross builds run under qemu-user against a benchmark pack's
# reference outputs (scripts/make_benchpack.py). Correctness only (qemu timings mean nothing).
# Needs: gcc-aarch64-linux-gnu gcc-arm-linux-gnueabihf qemu-user.
#   sh engine/kernel/benchpack/cross_check.sh <pack dir> [models...]     (default: d96; ~2 min per model and build)
set -eu
PACK=$(cd "$1" && pwd); shift
MODELS=${*:-d96}
SRC=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp "$SRC/stream/dcws.c" "$SRC/benchpack/dcwsbench.c" "$TMP/"
W="-O3 -ffast-math -static -Wall -Wextra -Werror"
aarch64-linux-gnu-gcc $W -march=armv8-a -o "$TMP/a64" "$TMP/dcwsbench.c" -lm
arm-linux-gnueabihf-gcc $W -march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard -o "$TMP/a32" "$TMP/dcwsbench.c" -lm
arm-linux-gnueabihf-gcc $W -march=armv7-a -mfpu=neon -mfloat-abi=hard -o "$TMP/a32nofma" "$TMP/dcwsbench.c" -lm
fail=0
for b in a64 a32 a32nofma; do
  q=qemu-arm; [ $b = a64 ] && q=qemu-aarch64
  for m in $MODELS; do
    for c in 1 16; do
      r=$($q "$TMP/$b" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c --ref "$PACK/ref/$m.bin" 2>&1) || fail=1
      printf '%-9s %-5s nch %-2s %s\n' $b $m $c "$(echo "$r" | grep -o 'parity.*' || echo "$r")"
    done
  done
done
[ $fail = 0 ] && echo "ARM parity: all PASS" || { echo "ARM parity: FAILURES"; exit 1; }
