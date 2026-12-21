#!/usr/bin/env bash
# Keep stdout for the result archive. Send live logs to the Mac on stderr.
set -euo pipefail
runtime=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$runtime/runtime-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
unset CPU MYACCEL_FORCE_CPU MYACCEL_ENABLE_6X6_STEM MYACCEL_PROFILE XCL_EMULATION_MODE XRT_INI_PATH
action=$1
if [[ $action == cpu || $action == benchmark-cpu ]]; then
  export CPU=1
else
  firmware=/lib/firmware/xilinx/flint
  export MYACCEL_XCLBIN="$firmware/flint.xclbin"
  if [[ ! -s $MYACCEL_XCLBIN || ! -s $firmware/build-info ]]; then
    echo "Missing FLINT firmware. Run make hls-deploy first." >&2
    exit 2
  fi
  read -r mode stem < "$firmware/build-info"
  [[ $stem == 0 || $stem == 1 ]] || { echo "Invalid stem mode" >&2; exit 2; }
  export MYACCEL_ENABLE_6X6_STEM="$stem"
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
if [[ $action == probe ]]; then
  flag=--int8-only
  if [[ $stem == 1 ]]; then flag=--int8-all; fi
  if [[ $mode == trace ]]; then
    flag=--int8-3x3-only
    export XRT_INI_PATH="$runtime/xrt-profile.ini"
  fi
  command=("$runtime/host_xrt_conv_test" "$MYACCEL_XCLBIN" "$flag")
else
  cat > input.bin
  command=("$runtime/yolo-myaccel-driver-aarch64" "$work/input.bin" "$work/output.bin")
  case "$action" in
    run|cpu) export MYACCEL_PROFILE=1 ;;
    benchmark|benchmark-cpu|profile)
      if [[ ${4:-} == async ]]; then
        export OMP_NUM_THREADS=2 OMP_PROC_BIND=false
        command+=(--async)
      else
        export OMP_PROC_BIND=true OMP_PLACES=cores
        command+=(--benchmark)
      fi
      command+=("${2:-1}" "${3:-10}")
      ;;
    *) echo "Unknown run mode $action" >&2; exit 2 ;;
  esac
  if [[ $action == profile ]]; then
    export MYACCEL_PROFILE=1
    case "$mode" in
      0) export XRT_INI_PATH="$runtime/xrt-host-profile.ini" ;;
      1|counters) export XRT_INI_PATH="$runtime/xrt-counters.ini" ;;
      trace) echo "Use make probe for the short trace image." >&2; exit 2 ;;
    esac
    command=(/usr/bin/time -v "${command[@]}")
  fi
fi

if [[ -n ${XRT_INI_PATH:-} ]]; then
  mkdir profile
  cd profile
fi
"${command[@]}" 2>&1 | tee "$work/run.log" >&2 || {
  status=$?
  # A rejected benchmark can still leave useful XRT traces.
  if [[ $action == profile ]]; then
    tar -czf - -C "$work" run.log profile
  fi
  exit "$status"
}
if [[ -n ${XRT_INI_PATH:-} ]]; then
  [[ -s xrt.run_summary && ( -s summary.csv || -s profile_summary.csv ) ]] ||
    { echo "Missing XRT summary" >&2; exit 1; }
  if [[ $mode == trace ]]; then
    awk '/^EVENTS$/ { events=1; next } /^DEPENDENCIES$/ { events=0 }
         events && NF { found=1 } END { exit !found }' device_trace_*.csv ||
      { echo "Missing XRT device trace events" >&2; exit 1; }
  elif [[ ! -s native_trace.csv && ! -s timeline_trace.csv ]]; then
    echo "Missing XRT host trace" >&2
    exit 1
  fi
fi
cd "$work"
rm -f input.bin
tar -czf - .
