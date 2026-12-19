#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

om=third_party/onnx-mlir
mkdir -p build
work=$(mktemp -d "$PWD/build/benchmark-test.XXXXXX")
trap 'rm -rf "$work"' EXIT
includes=(-I"$om/include" -I"$om" -I"$om/src/Runtime" -Idriver)
for src in driver/conv_metrics.c "$om"/src/Runtime/{OMTensor,OMTensorList,OMInstrument,OnnxDataType}.c \
           "$om"/src/Support/SmallFPConversion.c; do
  "${CC:-clang}" -std=c11 -D_GNU_SOURCE -O2 "${includes[@]}" -c "$src" -o "$work/$(basename "$src").o"
done
driver="$work/yolo-myaccel-driver-aarch64"
"${CXX:-clang++}" -std=c++17 -DFLINT_CONV_METRICS -O2 -Wall -Wextra -Werror \
  "${includes[@]}" driver/yolo_driver.cpp tests/myaccel/benchmark_graph.cpp \
  "$work"/*.o -pthread -o "$driver"

unset CPU MYACCEL_ENABLE_6X6_STEM TEST_FAILURE
run_benchmark() {
  "$driver" "" "$work/output.bin" --benchmark "$@" > "$work/log" 2>&1
}

MYACCEL_ENABLE_6X6_STEM=0 run_benchmark 1 4
grep -q 'YOLO_BENCHMARK .*warmup=1 runs=4 median_ms=.*p95_ms=' "$work/log"
test "$(grep -c 'phase=measured' "$work/log")" -eq 4
test "$(grep -c 'kernel=1x1 completed=42 host=0 wait_ms=84 copy_sync_ms=21' "$work/log")" -eq 6
grep -q 'kernel=6x6 completed=0 host=1' "$work/log"
MYACCEL_ENABLE_6X6_STEM=1 run_benchmark 0 1
grep -q 'kernel=6x6 completed=1 host=0' "$work/log"
for failure in partial all nan; do
  if TEST_FAILURE="$failure" run_benchmark 1 2; then
    echo "Accepted invalid inference ($failure)" >&2
    exit 1
  fi
  grep -q 'index=2 phase=measured' "$work/log"
  if grep -q '^YOLO_BENCHMARK ' "$work/log"; then exit 1; fi
done
if run_benchmark 0 0 || run_benchmark -1 3; then exit 1; fi

# Exercise the CPU-only board command, including the result archive.
cp scripts/kv260/run.sh "$work/"
dd if=/dev/zero bs=4915200 count=1 2>/dev/null |
  bash "$work/run.sh" benchmark-cpu 1 2 2>"$work/cpu.log" |
  tar -xz -C "$work"
grep -q 'kernel=3x3 completed=0 host=17' "$work/run.log"
grep -q 'YOLO_BENCHMARK .*warmup=1 runs=2' "$work/run.log"
test "$(wc -c < "$work/output.bin")" -eq 8568000
echo "PASS cold, warm, CPU, optional stem, fallback and nonfinite benchmark checks"
