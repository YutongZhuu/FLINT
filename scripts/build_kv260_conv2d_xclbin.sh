#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

fp32_dir=third_party/onnx-mlir/src/Accelerators/MyAccel/Runtime
int8_dir=hw/hls
target=${TARGET:-${VITIS_TARGET:-hw}}
out_dir=${VITIS_OUT_DIR:-${KV260_HLS_OUTPUT_DIR:-build/kv260-hls}}
platform=${PLATFORM:-${KV260_PLATFORM:-}}
kernel_clock_hz=${KV260_KERNEL_CLOCK_HZ:-100000000}

if [ -z "$platform" ]; then
  cat >&2 <<'EOF'
error: PLATFORM or KV260_PLATFORM is not set.

Set it to the KV260 Vitis platform name or .xpfm path, for example:

  export PLATFORM=/path/to/xilinx_kv260_*.xpfm

To discover installed platforms on a Vitis machine, try:

  platforminfo -l | grep -i kv260
EOF
  exit 2
fi

if ! command -v v++ >/dev/null 2>&1; then
  cat >&2 <<'EOF'
error: v++ was not found on PATH.

Run this on a Linux machine with AMD Vitis installed and sourced, for example:

  source /tools/Xilinx/Vitis/2022.1/settings64.sh
EOF
  exit 2
fi

mkdir -p "$out_dir"

objects=()
compile_kernel() {
  local name=$1 source=$2
  local object="$out_dir/$name.$target.xo"
  v++ --compile --target "$target" --platform "$platform" \
    --kernel "$name" --include "$(dirname "$source")" \
    --temp_dir "$out_dir/tmp/$name" --log_dir "$out_dir/log/$name" \
    --report_dir "$out_dir/report/$name" "$source" --output "$object"
  objects+=("$object")
}

compile_kernel conv1x1_kernel "$fp32_dir/Conv1x1Kernel.cpp"
compile_kernel conv3x3_kernel "$fp32_dir/Conv3x3Kernel.cpp"
compile_kernel conv1x1_i8_kernel "$int8_dir/Conv1x1Int8Kernel.cpp"
compile_kernel conv3x3_i8_kernel "$int8_dir/Conv3x3Int8Kernel.cpp"

xclbin="$out_dir/conv2d_kernel.$target.xclbin"
link_args=()
if [ "$target" = hw ]; then
  link_args+=(--advanced.param compiler.addOutputTypes=hw_export)
fi
v++ --link --target "$target" --platform "$platform" \
  --clock.defaultFreqHz "$kernel_clock_hz" \
  --temp_dir "$out_dir/tmp/link" --log_dir "$out_dir/log/link" \
  --report_dir "$out_dir/report/link" \
  ${link_args[@]+"${link_args[@]}"} "${objects[@]}" --output "$xclbin"

printf 'built %s\n' "$xclbin"
