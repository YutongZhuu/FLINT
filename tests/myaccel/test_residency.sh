#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=build/residency-tests
om=third_party/onnx-mlir
./scripts/prepare_myaccel.sh "$dir"
flags=(-O3 -fPIC -Ihw/hls -Idriver -I"$om/include" -I"$om" -I"$om/src/Runtime"
       -I"$om/src/Accelerators/MyAccel/Runtime")
objects=()
for src in driver/conv_metrics.c "$dir/MyConv.c" \
           "$om"/src/Runtime/{OMTensor,OMInstrument,OnnxDataType}.c \
           "$om/src/Support/SmallFPConversion.c"; do
  obj="$dir/$(basename "$src").o"
  "${CC:-clang}" "${flags[@]}" -D_GNU_SOURCE -std=c11 -c "$src" -o "$obj"
  objects+=("$obj")
done
"${CXX:-clang++}" "${flags[@]}" -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-label \
  -DMYACCEL_USE_XRT -DFLINT_MAC_TEST_IO -Itests/myaccel/native -pthread -shared \
  "$dir/MyAccelXrt.cpp" hw/hls/MacInt8.cpp "${objects[@]}" -o "$dir/runtime.so"
MYACCEL_XCLBIN=native .venv/bin/python tests/test_residency.py "$dir/runtime.so"
