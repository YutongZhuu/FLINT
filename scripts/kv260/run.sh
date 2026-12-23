#!/usr/bin/env bash
# Run inside a disposable SSH staging directory. Only the result archive goes to stdout.
set -euo pipefail
runtime=$PWD
fw=/lib/firmware/xilinx/flint
read -r mode abi kib cus < "$fw/build-info"
[[ $abi == npu-v1 && $kib =~ ^(256|512)$ && $cus =~ ^[12]$ ]] ||
  { echo "FLINT_ERROR stage=runner Expected FLNT v1 firmware. Build and deploy it first." >&2; exit 2; }
unset XCL_EMULATION_MODE XRT_INI_PATH
read -r action warmup runs workers sources period compact < request
input=images.i8
if [[ $action == run || $action == compare ]]; then input=input.ppm; fi
if [[ $action == stream || $action == video ]]; then input=frames; fi
# A deployment can replace the active path between suite calls. Hash and
# load the same private copy, outside the measured interval.
cp "$fw/flint.xclbin" "$runtime/flint.xclbin"
digest=$(sha256sum flint.xclbin)
command=("$runtime/npu_runner" "$runtime/flint.xclbin" "$runtime/program.flint" "$runtime/$input" "$kib" "$cus")
case "$action" in
  run) command+=(run "$runtime/detector.bin") ;;
  compare) command+=(compare "$runtime/detector.bin" "$warmup" "$runs") ;;
  video) command+=(video "$runtime/detector.bin" "$sources" "$period") ;;
  stream) command+=(stream "$runtime/detector.bin" "$sources" "$runs" "$period") ;;
  probe) command+=(probe) ;;
  benchmark|profile|tile-suite)
    [[ $workers -le $cus ]] || { echo "FLINT_ERROR stage=runner ASYNC=1 requires two CUs." >&2; exit 2; }
    command+=(benchmark "$warmup" "$runs" "$workers")
    ;;
  *) echo "FLINT_ERROR stage=runner Unknown action $action" >&2; exit 2 ;;
esac
if [[ $compact == 1 ]]; then command+=(--compact); fi
if [[ $action == profile ]]; then
  case "$mode" in
    0) export XRT_INI_PATH="$runtime/xrt-host-profile.ini" ;;
    1|counters) export XRT_INI_PATH="$runtime/xrt-counters.ini" ;;
    trace) export XRT_INI_PATH="$runtime/xrt-profile.ini" ;;
    *) echo "FLINT_ERROR stage=runner Unknown profiling mode $mode" >&2; exit 2 ;;
  esac
  command=(/usr/bin/time -v "${command[@]}")
fi

mkdir results
cd results
trap 'tar -czf - -C "$runtime/results" .' EXIT
if [[ $action == profile ]]; then
  mkdir profile
  cd profile
fi
{
  printf 'FLINT_FIRMWARE profile=%s abi=%s sram_kib=%s cus=%s xclbin_sha256=%s\n' \
    "$mode" "$abi" "$kib" "$cus" "${digest%% *}"
  if [[ $action == tile-suite ]]; then
    while read -r id; do
      printf 'FLINT_TILE id=%s\n' "$id"
      command[2]="$runtime/plans/$id.flint"
      "${command[@]}" || exit 1
      cmp -s heads.i8 "$runtime/expected.i8" ||
        { echo "FLINT_ERROR stage=tile-suite head mismatch for $id" >&2; exit 1; }
      rm heads.i8
    done < "$runtime/order"
  else
    "${command[@]}"
  fi
} 2>&1 | tee "$runtime/results/run.log" | sed '/^FLINT_DETECTION/d' >&2
if [[ $action == profile ]]; then
  mv heads.i8 ..
  [[ -s xrt.run_summary && ( -s summary.csv || -s profile_summary.csv ) ]] ||
    { echo "FLINT_ERROR stage=runner Missing XRT summary" >&2; exit 1; }
  if [[ $mode == trace ]]; then
    awk '/^EVENTS$/ { events=1; next } /^DEPENDENCIES$/ { events=0 }
         events && NF { found=1 } END { exit !found }' device_trace_*.csv ||
      { echo "FLINT_ERROR stage=runner Missing XRT device trace events" >&2; exit 1; }
  elif [[ ! -s native_trace.csv && ! -s timeline_trace.csv ]]; then
    echo "FLINT_ERROR stage=runner Missing XRT host trace" >&2
    exit 1
  fi
fi
