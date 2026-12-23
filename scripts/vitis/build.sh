#!/usr/bin/env bash
# The Mac sends a fresh working directory for each build.
set -e
action=${1:-hls-build}
strategy=${2:-default}
set --
mkdir -p build result/reports
# shellcheck disable=SC1091
source ./vitis.env
# shellcheck disable=SC1090
source "$VITIS_SETTINGS"
set -uo pipefail

[[ -f "$PLATFORM" ]] || { echo "FLINT_ERROR stage=hls-build Missing platform $PLATFORM" >&2; exit 2; }
[[ -d "$DEVICE_TREE_REPO" ]] || { echo "FLINT_ERROR stage=hls-build Missing $DEVICE_TREE_REPO" >&2; exit 2; }
for tool in v++ vivado xsct dtc xclbinutil bootgen python3; do
  command -v "$tool" >/dev/null || { echo "FLINT_ERROR stage=hls-build Missing $tool on Vitis server" >&2; exit 2; }
done

profile=${VITIS_PROFILE:-0}
compile_flags=(--report_level 2)
kernel=flint_npu
cus=${CUS:-1}
# Split the same 16 output lanes across frames only on explicit dual-CU builds.
channels=${MAC_CHANNELS:-$((16 / cus))}
kib=${SRAM_KIB:-256}
compile_flags+=(--define "FLINT_NPU_KIB=$kib" --define "FLINT_MAC_CHANNELS=$channels")
link_flags=(--connectivity.nk "$kernel:$cus" --report_level 1
            --advanced.param compiler.addOutputTypes=hw_export)
if [[ $strategy != default ]]; then
  link_flags+=(--vivado.prop "run.impl_1.strategy=$strategy")
fi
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
    for ((i=1; i<=cus; i++)); do
      for ((port=0; port<3; port++)); do
        mode=counters
        if [[ $port == 1 ]]; then mode=$monitor; fi
        link_flags+=(--profile.data "$kernel:${kernel}_$i:m_axi_gmem$port:$mode")
      done
    done
    ;;
  *) echo "FLINT_ERROR stage=hls-build VITIS_PROFILE must be 0, 1, counters or trace" >&2; exit 2 ;;
esac

run_vitis() {
  local step=$1
  shift
  mkdir -p "build/$step"/{tmp,reports,logs}
  v++ --target hw --platform "$PLATFORM" --save-temps \
    --temp_dir "build/$step/tmp" --report_dir "build/$step/reports" \
    --log_dir "build/$step/logs" "$@"
}

# Capture each stage before the next can fail. Runtime counters are independent.
printf 'FLINT_BUILD kernel=%s cus=%s sram_kib=%s profile=%s requested_hz=%s action=%s strategy=%s mac_channels=%s\n' \
  "$kernel" "$cus" "$kib" "$profile" "${KV260_KERNEL_CLOCK_HZ:-100000000}" "$action" "$strategy" "$channels" |
  tee result/reports/summary.txt
rc=0
if [[ $action == hls-relink ]]; then
  echo "FLINT_INFO stage=hls-relink Reusing verified build/$kernel.xo and synthesis reports."
else
  run_vitis "$kernel" --compile --kernel "$kernel" --include hw/hls \
    "${compile_flags[@]}" hw/hls/Npu.cpp --output "build/$kernel.xo" 2>&1 |
    tee result/reports/compile.log || rc=$?
fi
python3 scripts/vitis/reports.py "$kernel"
if (( rc )); then exit "$rc"; fi
sha256sum "build/$kernel.xo" hw/hls/* vitis.env scripts/vitis/build.sh > build/compile.sha256

run_vitis link --link --clock.defaultFreqHz "${KV260_KERNEL_CLOCK_HZ:-100000000}" \
  "${link_flags[@]}" "build/$kernel.xo" --output build/flint.xclbin 2>&1 | tee result/reports/link.log || rc=$?
if (( rc )); then
  # Vitis can fail timing before the normal post-link reports run.
  timing=$(find build/link/tmp -name dr_timing_summary.rpt -type f -print -quit)
  if [[ -s $timing ]]; then
    cp "$timing" result/reports/timing_summary.rpt
    python3 scripts/vitis/reports.py route
  fi
  exit "$rc"
fi
if [[ $strategy != default ]]; then
  # The routed checkpoint can predate post-route physical optimization.
  design=$(find build/link/tmp -type f -path '*/vpl/prj/prj.xpr' -print -quit)
else
  design=$(find build/link/tmp -type f -name '*_routed.dcp' -print -quit)
fi
[[ -s "$design" ]] || { echo "FLINT_ERROR stage=hls-build Missing routed Vivado design" >&2; exit 1; }
vivado -mode batch -notrace -nojournal -nolog -source scripts/vitis/post_route_reports.tcl \
  -tclargs "$design" result/reports 2>&1 | tee result/reports/route.log || rc=$?
python3 scripts/vitis/reports.py route
if (( rc )); then exit "$rc"; fi
for report in timing_summary clocks utilization utilization_hierarchical power; do
  [[ -s result/reports/$report.rpt ]] || { echo "FLINT_ERROR stage=hls-build Missing $report.rpt" >&2; exit 1; }
done

# Generate and check the overlay against the same link that produced the bitstream.
export KV260_APP_NAME=flint
./scripts/vitis/generate_dtbo.sh build/flint.xsa build/flint.dtbo
./scripts/vitis/package_firmware.sh build/flint.xclbin build/flint.dtbo result/firmware
(
  cd result/firmware
  printf '%s npu-v1 %s %s\n' "$profile" "$kib" "$cus" > build-info
  sha256sum flint.bit.bin flint.dtbo flint.xclbin shell.json build-info > SHA256SUMS
)
touch complete
echo "FLINT_INFO stage=hls-build Finished. Run make hls-fetch on the Mac."
