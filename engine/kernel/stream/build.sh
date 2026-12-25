#!/bin/sh
# Build the streaming kernel into engine/kernel/build/ (install by rename):
#   libdcws.so          optimised, AVX2+FMA (x86-64-v3) or NEON on ARM
#   libdcws_generic.so  optimised code, portable C GEMM (no SIMD flags)
#   libdcws_ref.so      the scalar reference (parity tests)
#   libdcwt.so          stream-native text decoding of the kernel's output (no fast-math: same text as Python)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/../build"
mkdir -p "$OUT"
CC=${CC:-cc}
F="-fPIC -shared -fvisibility=hidden -Wall -Wextra"
case "$(uname -m)" in
  x86_64) ISA="-march=x86-64-v3" ;;
  aarch64|arm64) ISA="-march=armv8-a" ;;
  *) ISA="" ;;
esac
$CC -O3 $ISA -ffast-math $F -o "$OUT/libdcws.so.tmp" "$HERE/dcws.c" -lm
$CC -O3 -ffast-math $F -o "$OUT/libdcws_generic.so.tmp" "$HERE/dcws.c" -lm
$CC -O2 $F -o "$OUT/libdcws_ref.so.tmp" "$HERE/dcws_ref.c" -lm
$CC -O2 $F -o "$OUT/libdcwt.so.tmp" "$HERE/dcwt.c" -lm
for l in libdcws libdcws_generic libdcws_ref libdcwt; do mv "$OUT/$l.so.tmp" "$OUT/$l.so"; done
echo "built $OUT/libdcws.so libdcws_generic.so libdcws_ref.so libdcwt.so"
