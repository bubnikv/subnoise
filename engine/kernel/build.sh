#!/bin/sh
# Build libdcwn.so (the narrow fused kernel with a C interface) into engine/kernel/build/.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cmake -S "$HERE" -B "$HERE/build" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$HERE/build" -j"$(nproc)"   # the linker replaces libdcwn.so by a new file (safe while loaded)
echo "built $HERE/build/libdcwn.so"
