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
# int8 (dcws_set_int8): x86 AVX-VNNI as the reference, ARMv8.2 dotprod (sdot) and plain ARMv8 (portable int8)
if grep -qw avx_vnni /proc/cpuinfo; then
  gcc -O3 -march=x86-64-v3 -mavxvnni -ffast-math -o "$TMP/x86q" "$TMP/dcwsbench.c" -lm
  aarch64-linux-gnu-gcc $W -march=armv8.2-a+dotprod -o "$TMP/a64dp" "$TMP/dcwsbench.c" -lm
  for m in $MODELS; do
    "$TMP/x86q" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --int8 1 --write-ref "$TMP/$m.q8.bin" > /dev/null
    for b in a64dp a64; do
      for c in 1 16; do
        # int8 is exact in its integer products but not bit-identical across ISAs: float rounding (~1e-6) elsewhere
        # occasionally moves an activation across a rounding boundary; tolerance max |diff| 0.05, top flips 1 %
        r=$(qemu-aarch64 -cpu max "$TMP/$b" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c --int8 1 \
            --ref "$TMP/$m.q8.bin" 2>&1 | grep -o 'parity.*') || true
        v=$(echo "$r" | awk '{d = $4 + 0; f = $9 + 0; print (d <= 0.05 && f <= 1.0) ? "PASS" : "FAIL"}')
        [ "$v" = PASS ] || fail=1
        printf '%-9s %-5s nch %-2s int8 %s -> %s (int8 tolerance)\n' $b $m $c "$(echo "$r" | sed "s/: [A-Z]*$//")" "$v"
      done
    done
  done
fi
# AArch64 runtime dispatch (stream/dcws_dispatch.c, as libdcws.so on AArch64): both variants behind one entry point;
# qemu -cpu cortex-a53 (no dotprod) must pick "neon", -cpu max "neon+dotprod"; float parity against the pack's
# reference, int8 against the x86 int8 reference where it was written above
if [ -f "$SRC/stream/dcws_dispatch.c" ]; then
  cp "$SRC/stream/dcws_dispatch.c" "$SRC/stream/dcws_rename.h" "$TMP/"
  D="-O3 -ffast-math -Wall -Wextra -Werror"
  aarch64-linux-gnu-gcc $D -march=armv8.2-a+dotprod -DDCWS_VARIANT=dcws_dot_ -include "$TMP/dcws_rename.h" \
      -c "$TMP/dcws.c" -o "$TMP/dot.o"
  aarch64-linux-gnu-gcc $D -march=armv8-a -DDCWS_VARIANT=dcws_neon_ -include "$TMP/dcws_rename.h" \
      -c "$TMP/dcws.c" -o "$TMP/neon.o"
  aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -c "$TMP/dcws_dispatch.c" -o "$TMP/disp.o"
  aarch64-linux-gnu-gcc $W -march=armv8-a -DDCWS_EXTERN -o "$TMP/a64disp" "$TMP/dcwsbench.c" "$TMP/disp.o" \
      "$TMP/dot.o" "$TMP/neon.o" -lm
  for cpu in cortex-a53 max; do
    want=neon; [ $cpu = max ] && want=neon+dotprod
    for m in $MODELS; do
      for c in 1 16; do
        r=$(qemu-aarch64 -cpu $cpu "$TMP/a64disp" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c \
            --ref "$PACK/ref/$m.bin" 2>&1) || fail=1
        isa=$(echo "$r" | sed -n 's/.*isa \([a-z0-9+]*\) .*/\1/p' | head -1)
        [ "$isa" = $want ] || { fail=1; isa="$isa (WRONG, want $want)"; }
        printf 'disp %-10s %-5s nch %-2s isa %s | %s\n' $cpu $m $c "$isa" "$(echo "$r" | grep -o 'parity.*' || echo "$r")"
        if [ -f "$TMP/$m.q8.bin" ]; then
          r=$(qemu-aarch64 -cpu $cpu "$TMP/a64disp" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c \
              --int8 1 --ref "$TMP/$m.q8.bin" 2>&1) || true
          q=$(echo "$r" | grep -o 'parity.*') || true
          v=$(echo "$q" | awk '{d = $4 + 0; f = $9 + 0; print (d <= 0.05 && f <= 1.0) ? "PASS" : "FAIL"}')
          [ "$v" = PASS ] || fail=1
          printf 'disp %-10s %-5s nch %-2s int8 %s | %s -> %s\n' $cpu $m $c "$(echo "$r" | grep -o 'int8 matrix layers ([a-z C]*)')" \
              "$(echo "$q" | sed "s/: [A-Z]*$//")" "$v"
        fi
      done
    done
  done
fi
[ $fail = 0 ] && echo "ARM parity: all PASS" || { echo "ARM parity: FAILURES"; exit 1; }
