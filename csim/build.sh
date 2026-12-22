#!/bin/sh
# Build subnoise._csim (the C++ simulator) with the training venv's Python and copy it into the package.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-$HOME/venv_pytorch/bin/python}
cmake -S "$HERE" -B "$HERE/build" -DPython_EXECUTABLE="$PY" -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build "$HERE/build" -j"$(nproc)"
cp "$HERE"/build/_csim*.so "$HERE/../subnoise/"
echo "built $(ls "$HERE"/../subnoise/_csim*.so)"
