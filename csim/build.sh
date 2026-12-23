#!/bin/sh
# Build subnoise._csim (the C++ simulator) with the training venv's Python and copy it into the package.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-$HOME/venv_pytorch/bin/python}
cmake -S "$HERE" -B "$HERE/build" -DPython_EXECUTABLE="$PY" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$HERE/build" -j"$(nproc)"
# install by rename, never by overwrite: a running trainer has the old file mapped, and overwriting it
# in place crashed run6b with SIGBUS (2026-12-23); after a rename it keeps the old inode
for so in "$HERE"/build/_csim*.so; do
    tmp="$HERE/../subnoise/.$(basename "$so").tmp"
    cp "$so" "$tmp"
    mv -f "$tmp" "$HERE/../subnoise/$(basename "$so")"
done
echo "built $(ls "$HERE"/../subnoise/_csim*.so)"
