#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

onnx_mlir=${ONNX_MLIR_BIN:-third_party/onnx-mlir/build-host-exact/Release/bin/onnx-mlir}
model=${AARCH64_MODEL:-models/yolov5n-int8.onnx}
expected_calls=${MYACCEL_EXPECTED_FUSED_CONVS:-60}
expected_joins=${MYACCEL_EXPECTED_JOINS:-4}
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/myaccel-qdq-fusion.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT

.venv/bin/python scripts/yolo/plan_mac.py "$model" "$test_dir/planned.onnx"
model="$test_dir/planned.onnx"

check_fusion() {
  local label=$1 output="$test_dir/$1"
  shift
  "$onnx_mlir" --maccel=MyAccel --disable-recompose --EmitMLIR "$@" \
    -o "$output" "$model"

  # KrnlCall puts the destination first. Later operands include INT8 inputs
  # even if the destination has incorrectly reverted to float.
  awk -v expected="$expected_calls" -v expected_joins="$expected_joins" -v label="$label" '
    /funcName = "flint_conv_i8"/ {
      fused++
      if ($0 ~ /: *\(memref<[^,>]*xi8[,>]/ && $0 ~ /numOfOutput = 1 :/) int8++
    }
    /funcName = "flint_join_i8"/ { joins++ }
    /funcName = "my_conv_(qdq_i8|qdq_i8_f32|f32)"/ { fp32++ }
    END {
      ok = fused == expected && int8 == expected && joins == expected_joins && !fp32
      printf "%s %s fused_qdq_conv_calls=%d int8_outputs=%d joins=%d fp32_fallbacks=%d\n",
          ok ? "PASS" : "FAIL", label, fused, int8, joins, fp32
      exit !ok
    }' "$output.onnx.mlir"
}

check_fusion native -O0
check_fusion board --mtriple="${AARCH64_TARGET:-aarch64-unknown-linux-gnu}" \
  --mcpu=cortex-a53 --parallel --simd-data-layout "-O${ONNX_MLIR_OPT_LEVEL:-3}"
