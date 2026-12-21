#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

test_binary=build/test-myaccel-qdq-runtime
./scripts/prepare_myaccel.sh build/qdq-tests

${CC:-clang} -std=c11 -O2 -D_GNU_SOURCE \
  -Ithird_party/onnx-mlir/include \
  -Ithird_party/onnx-mlir \
  -Ithird_party/onnx-mlir/src/Runtime \
  -Ithird_party/onnx-mlir/src/Accelerators/MyAccel/Runtime \
  -Ihw/hls -Idriver -pthread \
  tests/myaccel/qdq_conv_runtime_test.c \
  build/qdq-tests/MyConv.c driver/conv_metrics.c \
  third_party/onnx-mlir/src/Runtime/OMTensor.c \
  third_party/onnx-mlir/src/Runtime/OMInstrument.c \
  third_party/onnx-mlir/src/Runtime/OnnxDataType.c \
  third_party/onnx-mlir/src/Support/SmallFPConversion.c \
  -lm -o "$test_binary"

"$test_binary"
