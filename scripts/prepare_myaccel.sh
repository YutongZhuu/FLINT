#!/usr/bin/env bash
# Stage FLINT's changes to the pinned MyAccel runtime and probes without
# editing the submodule. Always start from the checked-out source files.
set -euo pipefail
src=third_party/onnx-mlir/src/Accelerators/MyAccel
dest=${1:?expected build directory}
mkdir -p "$dest"
cp "$src/Runtime/MyConv.c" "$src/Runtime/MyAccelXrt.cpp" \
   "$src/Test/HlsInt8ConvKernelsTest.cpp" "$src/Test/HostXrtConvTest.cpp" "$dest/"
patch -s -f -F 0 -d "$dest" -p1 < scripts/myaccel.patch
