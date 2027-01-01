#!/bin/sh
# SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE)
# Build the streaming kernel into engine/kernel/build/ (install by rename):
#   libdcws.so          optimised: on x86-64 AVX2+FMA (+ AVX-VNNI or AVX-512 VNNI where present: fast int8) or SSE2 picked at load
#                       (dcws_dispatch.c; DCWS_ISA=sse / avx2 / vnni512 forces), NEON on ARM (AArch64: ARMv8.2
#                       dotprod (fast int8: Pi 5, recent phones), ARMv8.6 i8mm (newer phones) or plain ARMv8, picked at load; AArch32 with VFPv4)
#   libdcws_sse.so      x86-64: the SSE2 variant alone
#   libdcws_generic.so  optimised code in portable C (no SIMD: DCWS_NO_SIMD)
#   libdcws_ref.so      the scalar reference (parity tests)
#   libdcwt.so          stream-native text decoding of the kernel's output (no fast-math: same text as Python)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/../build"
mkdir -p "$OUT"
CC=${CC:-cc}
F="-fPIC -shared -fvisibility=hidden -Wall -Wextra"
# by the compiler's target, not uname (32-bit Raspberry Pi OS often runs a 64-bit kernel; cross builds: CC=...)
case "$($CC -dumpmachine)" in
  x86_64*) ISA="-march=x86-64-v3" ;;
  aarch64*|arm64*) ISA="-march=armv8-a" ;;
  arm*hf*) ISA="-march=armv7-a -mfpu=neon-vfpv4 -mfloat-abi=hard" ;;   # Pi 2 v1.2 / 3 / 4 / 5 on 32-bit OS
  *) ISA="" ;;
esac
case "$($CC -dumpmachine)" in
  x86_64*)   # one library for every x86-64 PC: AVX2+FMA and SSE2 variants, picked at load (dcws_dispatch.c)
    TMP=$(mktemp -d)
    $CC -O3 -march=x86-64-v3 -mavxvnni -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_vnni_ \
        -include "$HERE/dcws_rename.h" -c "$HERE/dcws.c" -o "$TMP/vnni.o"
    $CC -O3 -march=x86-64-v3 -mavx512f -mavx512vl -mavx512vnni -mprefer-vector-width=256 -ffast-math -fPIC -Wall \
        -Wextra -DDCWS_VARIANT=dcws_vnni512_ -include "$HERE/dcws_rename.h" -c "$HERE/dcws.c" -o "$TMP/vnni512.o"
    $CC -O3 -march=x86-64-v3 -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_avx2_ -include "$HERE/dcws_rename.h" \
        -c "$HERE/dcws.c" -o "$TMP/avx2.o"
    $CC -O3 -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_sse_ -include "$HERE/dcws_rename.h" \
        -c "$HERE/dcws.c" -o "$TMP/sse.o"
    $CC -O2 $F -o "$OUT/libdcws.so.tmp" "$HERE/dcws_dispatch.c" "$TMP/vnni.o" "$TMP/vnni512.o" "$TMP/avx2.o" "$TMP/sse.o" -lm
    $CC -O3 -ffast-math $F -o "$OUT/libdcws_sse.so.tmp" "$HERE/dcws.c" -lm
    mv "$OUT/libdcws_sse.so.tmp" "$OUT/libdcws_sse.so"
    rm -r "$TMP" ;;
  aarch64*|arm64*)   # dotprod and plain NEON variants, picked at load (dcws_dispatch.c: HWCAP_ASIMDDP)
    TMP=$(mktemp -d)
    $CC -O3 -march=armv8.2-a+dotprod+i8mm -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_mm_ \
        -include "$HERE/dcws_rename.h" -c "$HERE/dcws.c" -o "$TMP/mm.o"
    $CC -O3 -march=armv8.2-a+dotprod -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_dot_ \
        -include "$HERE/dcws_rename.h" -c "$HERE/dcws.c" -o "$TMP/dot.o"
    $CC -O3 -march=armv8-a -ffast-math -fPIC -Wall -Wextra -DDCWS_VARIANT=dcws_neon_ \
        -include "$HERE/dcws_rename.h" -c "$HERE/dcws.c" -o "$TMP/neon.o"
    $CC -O2 $F -o "$OUT/libdcws.so.tmp" "$HERE/dcws_dispatch.c" "$TMP/mm.o" "$TMP/dot.o" "$TMP/neon.o" -lm
    rm -r "$TMP" ;;
  *) $CC -O3 $ISA -ffast-math $F -o "$OUT/libdcws.so.tmp" "$HERE/dcws.c" -lm ;;
esac
$CC -O3 -ffast-math -DDCWS_NO_SIMD $F -o "$OUT/libdcws_generic.so.tmp" "$HERE/dcws.c" -lm
$CC -O2 $F -o "$OUT/libdcws_ref.so.tmp" "$HERE/dcws_ref.c" -lm
$CC -O2 $F -o "$OUT/libdcwt.so.tmp" "$HERE/dcwt.c" -lm
for l in libdcws libdcws_generic libdcws_ref libdcwt; do mv "$OUT/$l.so.tmp" "$OUT/$l.so"; done
echo "built $OUT/libdcws.so libdcws_generic.so libdcws_ref.so libdcwt.so"
