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
  aarch64-linux-gnu-gcc $W -march=armv8.2-a+dotprod+i8mm -o "$TMP/a64mm" "$TMP/dcwsbench.c" -lm
  for m in $MODELS; do
    "$TMP/x86q" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --int8 1 --write-ref "$TMP/$m.q8.bin" > /dev/null
    # int8 matrix layers and int8 attention (dcws_set_attn8): the x86 VNNI reference of both
    "$TMP/x86q" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --int8 1 --attn8 1 --write-ref "$TMP/$m.qa8.bin" \
        > /dev/null
    # int8 is exact in its integer products but not bit-identical across ISAs: float rounding (~1e-6) elsewhere
    # occasionally moves an activation across a rounding boundary (the pack's random weights have many near ties:
    # x86 portable C vs VNNI flips 1.0 % of frames with int8 matrices alone). Cross-ISA tolerance: max |diff| 0.05,
    # top flips 1 % (int8) / 2 % (+ int8 attention, which adds rounding points: queries, keys, values, probabilities;
    # its own effect is ~1.5 %). Within ARM, dotprod must equal portable C (the integer products exactly: max |diff|
    # 1e-3, flips 0.05 %); portable C is checked against subnoise/quant.attn_int8 by tests/test_kernel_stream.py.
    for mode in "int8:--int8 1:q8:1.0" "int8+attn8:--int8 1 --attn8 1:qa8:2.0"; do
      lab=${mode%%:*}; rest=${mode#*:}; opt=${rest%%:*}; rest=${rest#*:}; suf=${rest%%:*}; ftol=${rest#*:}
      for c in 1 16; do
        r=$(qemu-aarch64 -cpu max "$TMP/a64" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c $opt \
            --ref "$TMP/$m.$suf.bin" --write-ref "$TMP/$m.$suf.arm$c.bin" 2>&1 | grep -o 'parity.*') || true
        v=$(echo "$r" | awk -v t=$ftol '{d = $4 + 0; f = $9 + 0; print (d <= 0.05 && f <= t) ? "PASS" : "FAIL"}')
        [ "$v" = PASS ] || fail=1
        printf '%-9s %-5s nch %-2s %s %s -> %s (vs x86, int8 tolerance)\n' a64 $m $c $lab "$(echo "$r" | sed "s/: [A-Z]*$//")" "$v"
        r=$(qemu-aarch64 -cpu max "$TMP/a64dp" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c $opt \
            --ref "$TMP/$m.$suf.arm$c.bin" 2>&1 | grep -o 'parity.*') || true
        v=$(echo "$r" | awk '{d = $4 + 0; f = $9 + 0; print (d <= 1e-3 && f <= 0.05) ? "PASS" : "FAIL"}')
        [ "$v" = PASS ] || fail=1
        printf '%-9s %-5s nch %-2s %s %s -> %s (vs ARM portable C)\n' a64dp $m $c $lab "$(echo "$r" | sed "s/: [A-Z]*$//")" "$v"
        r=$(qemu-aarch64 -cpu max "$TMP/a64mm" "$PACK/models/$m.dcws" "$PACK/mags.bin" --reps 1 --nch $c $opt \
            --ref "$TMP/$m.$suf.arm$c.bin" 2>&1 | grep -o 'parity.*') || true
        v=$(echo "$r" | awk '{d = $4 + 0; f = $9 + 0; print (d <= 1e-3 && f <= 0.05) ? "PASS" : "FAIL"}')
        [ "$v" = PASS ] || fail=1
        printf '%-9s %-5s nch %-2s %s %s -> %s (vs ARM portable C)\n' a64mm $m $c $lab "$(echo "$r" | sed "s/: [A-Z]*$//")" "$v"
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
  aarch64-linux-gnu-gcc $D -march=armv8.2-a+dotprod+i8mm -DDCWS_VARIANT=dcws_mm_ -include "$TMP/dcws_rename.h" \
      -c "$TMP/dcws.c" -o "$TMP/mm.o"
  aarch64-linux-gnu-gcc $D -march=armv8-a -DDCWS_VARIANT=dcws_neon_ -include "$TMP/dcws_rename.h" \
      -c "$TMP/dcws.c" -o "$TMP/neon.o"
  aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -c "$TMP/dcws_dispatch.c" -o "$TMP/disp.o"
  aarch64-linux-gnu-gcc $W -march=armv8-a -DDCWS_EXTERN -o "$TMP/a64disp" "$TMP/dcwsbench.c" "$TMP/disp.o" \
      "$TMP/mm.o" "$TMP/dot.o" "$TMP/neon.o" -lm
  for cpu in cortex-a53 neoverse-n1 max; do
    want=neon; [ $cpu = neoverse-n1 ] && want=neon+dotprod; [ $cpu = max ] && want=neon+dotprod+i8mm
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
