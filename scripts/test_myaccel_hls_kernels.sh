#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

accel=third_party/onnx-mlir/src/Accelerators/MyAccel
./scripts/prepare_myaccel.sh build/hls-tests/myaccel

run_kernel_test() {
  local exe=build/hls-tests/$1
  shift
  "${CXX:-clang++}" -std=c++17 -O2 -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -Wno-unused-label -I "$accel/Runtime" -I hw/hls \
    "$@" -o "$exe"
  "$exe"
}

run_kernel_test hls-conv-kernels-test \
  "$accel/Runtime/Conv1x1Kernel.cpp" "$accel/Runtime/Conv3x3Kernel.cpp" \
  "$accel/Test/HlsConvKernelsTest.cpp"
run_kernel_test hls-int8-conv-kernel-test \
  hw/hls/Conv1x1Int8Kernel.cpp hw/hls/Conv3x3Int8Kernel.cpp \
  -Itests/myaccel build/hls-tests/myaccel/HlsInt8ConvKernelsTest.cpp
run_kernel_test conv6x6-stem-int8-kernel-test \
  hw/hls/Conv6x6StemInt8Kernel.cpp tests/myaccel/conv6x6_stem_int8_kernel_test.cpp
run_kernel_test hls-fused-int8-kernel-test \
  hw/hls/Conv3x3ActDual1x1Int8Kernel.cpp tests/myaccel/HlsFusedInt8KernelTest.cpp
