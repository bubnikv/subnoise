#!/bin/sh
# Build libdcws.so (the streaming kernel, scalar reference) into engine/kernel/build/; install by rename.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/../build"
mkdir -p "$OUT"
cc -O2 -fPIC -shared -fvisibility=hidden -Wall -Wextra -o "$OUT/libdcws.so.tmp" "$HERE/dcws.c" -lm
mv "$OUT/libdcws.so.tmp" "$OUT/libdcws.so"
echo "built $OUT/libdcws.so"
