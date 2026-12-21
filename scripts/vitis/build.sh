#!/usr/bin/env bash
# The Mac sends a fresh working directory for each build.
set -e
# shellcheck disable=SC1091
source ./vitis.env
# shellcheck disable=SC1090
source "$VITIS_SETTINGS"
set -uo pipefail

[[ -f "$PLATFORM" ]] || { echo "Missing platform $PLATFORM" >&2; exit 2; }
[[ -d "$DEVICE_TREE_REPO" ]] || { echo "Missing $DEVICE_TREE_REPO" >&2; exit 2; }
for tool in v++ vivado xsct dtc xclbinutil bootgen; do
  command -v "$tool" >/dev/null || { echo "Missing $tool on Vitis server" >&2; exit 2; }
done

profile=${VITIS_PROFILE:-0}
compile_flags=(--report_level 2)
link_flags=(--connectivity.nk mac_i8:2 --report_level 1
            --advanced.param compiler.addOutputTypes=hw_export)
case "$profile" in
  0) ;;
  1|counters|trace)
    compile_flags+=(--profile.stall all:all:all)
    monitor=counters
    if [[ $profile == trace ]]; then
      # The KV260 platform needs an on-chip FIFO for short device traces.
      monitor=all
      link_flags+=(--profile.trace_memory FIFO:8K)
    fi
    link_flags+=(--profile.stall "all:all:$monitor")
    for cu in mac_i8_1 mac_i8_2; do
      link_flags+=(--profile.data "mac_i8:$cu:m_axi_gmem0:$monitor")
      for port in 1 2 3; do
        link_flags+=(--profile.data "mac_i8:$cu:m_axi_gmem$port:counters")
      done
    done
    ;;
  *) echo "VITIS_PROFILE must be 0, 1, counters or trace" >&2; exit 2 ;;
esac

mkdir -p build result/reports
objects=()
run_vitis() {
  local step=$1
  shift
  mkdir -p "build/$step"/{tmp,reports,logs}
  v++ --target hw --platform "$PLATFORM" --save-temps \
    --temp_dir "build/$step/tmp" --report_dir "build/$step/reports" \
    --log_dir "build/$step/logs" "$@"
}

compile_kernel() {
  local name=$1 source=$2 report
  run_vitis "$name" --compile --kernel "$name" --include "$(dirname "$source")" \
    "${compile_flags[@]}" "$source" --output "build/$name.xo"
  objects+=("build/$name.xo")
  report=$(find "build/$name" -path "*/hls_reports/${name}_csynth.rpt" -print -quit)
  [[ -s "$report" ]] || { echo "Missing HLS report for $name" >&2; exit 1; }
  cp "$report" result/reports/
  if [[ $name == mac_i8 ]]; then
    # The non-inlined multiply function can have its own loop/II report.
    mkdir -p result/reports/mac_i8
    find "build/$name" -name '*_csynth.rpt' ! -name "${name}_csynth.rpt" \
      -exec cp {} result/reports/mac_i8/ \;
  fi
}

if [[ ${MIXED:-0} == 1 ]]; then
  fp32=third_party/onnx-mlir/src/Accelerators/MyAccel/Runtime
  compile_kernel conv1x1_kernel "$fp32/Conv1x1Kernel.cpp"
  compile_kernel conv3x3_kernel "$fp32/Conv3x3Kernel.cpp"
fi
compile_kernel mac_i8 hw/hls/MacInt8.cpp

run_vitis link --link --clock.defaultFreqHz "${KV260_KERNEL_CLOCK_HZ:-100000000}" \
  "${link_flags[@]}" "${objects[@]}" --output build/flint.xclbin
checkpoint=$(find build/link/tmp -type f -name '*_routed.dcp' -print -quit)
[[ -s "$checkpoint" ]] || { echo "Missing routed Vivado checkpoint" >&2; exit 1; }
vivado -mode batch -notrace -nojournal -nolog -source scripts/vitis/post_route_reports.tcl \
  -tclargs "$checkpoint" result/reports
for report in timing_summary clocks utilization utilization_hierarchical power; do
  [[ -s result/reports/$report.rpt ]] || { echo "Missing $report.rpt" >&2; exit 1; }
done

# Generate and check the overlay against the same link that produced the bitstream.
export KV260_APP_NAME=flint
./scripts/vitis/generate_dtbo.sh build/flint.xsa build/flint.dtbo
./scripts/vitis/package_firmware.sh build/flint.xclbin build/flint.dtbo result/firmware
(
  cd result/firmware
  printf '%s mac-v2\n' "$profile" > build-info
  sha256sum flint.bit.bin flint.dtbo flint.xclbin shell.json build-info > SHA256SUMS
)
touch complete
echo "HLS build finished. Run make hls-fetch on the Mac."
