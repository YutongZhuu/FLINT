#!/usr/bin/env bash
# Runs on the Mac. Only the files named below cross the SSH connections.
set -eo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source ./.env
  set +a
fi
set -u

require() {
  local name missing=""
  for name in "$@"; do
    [[ ${!name:-} =~ [^[:space:]] ]] || missing+=" $name"
  done
  if [[ -n $missing ]]; then
    echo "Set$missing in .env or the environment (see .env.example)." >&2
    exit 2
  fi
}

action=$1
case "$action" in
  clean)
    rm -rf hw/build hw/report
    [[ -d build && ! -L build ]] || exit 0
    shopt -s nullglob dotglob
    for path in build/*; do
      case "$path" in
        build/aarch64-linux-*-sysroot|build/aarch64-sysroot-*-debs) continue ;;
      esac
      # A custom sysroot or package cache can be nested inside build/.
      for keep in "${AARCH64_SYSROOT:-}" "${AARCH64_SYSROOT_DEB_DIR:-}"; do
        [[ -d "$keep" ]] || continue
        [[ "$path" -ef "$keep" || "$(cd "$keep" && pwd -P)/" == "$PWD/$path/"* ]] && continue 2
      done
      rm -rf "$path"
    done
    exit 0
    ;;
  sysroot-jammy) exec ./scripts/mac/fetch_sysroot.sh ;;
  health)
    require KV260_HOST
    exec ssh -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
      -- "$KV260_HOST" 'timeout -k 3s 30s python3 -u -' < scripts/kv260/health.py
    ;;
  test-fusion) exec ./tests/myaccel/test_qdq_fusion.sh ;;
  run-local)
    ./scripts/yolo/build_local.sh
    "${LOCAL_DRIVER_OUT:-build/yolo-myaccel-driver}" build/bus-input.bin build/bus-myaccel.bin
    exec .venv/bin/python scripts/yolo/postprocess_yolo.py samples/bus.jpg build/bus-myaccel.bin
    ;;
  hls-build)
    [[ ${MIXED:-0} == 0 || $MIXED == 1 ]] || { echo "MIXED must be 0 or 1." >&2; exit 2; }
    [[ ${NPU:-0} == 0 || $NPU == 1 ]] || { echo "NPU must be 0 or 1." >&2; exit 2; }
    if [[ ${NPU:-0} == 1 ]]; then
      [[ ${MIXED:-0} == 0 ]] || { echo "MIXED and NPU are separate firmware targets." >&2; exit 2; }
      [[ ${NPU_KIB:-256} =~ ^(256|512)$ && ${NPU_CUS:-2} =~ ^[12]$ ]] ||
        { echo "Use NPU_KIB=256 or 512 and NPU_CUS=1 or 2." >&2; exit 2; }
    fi
    require VITIS_HOST VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO
    for name in VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO; do
      [[ ${!name} == /* ]] || { echo "$name must be an absolute path on the Vitis server." >&2; exit 2; }
    done
    ;;
  hls-logs|hls-fetch) require VITIS_HOST ;;
  mlir-build) ;;
  hls-deploy|mlir-deploy|probe|run|benchmark|profile|npu-run) require KV260_HOST ;;
  *) echo "Unknown action: $action. See make help." >&2; exit 2 ;;
esac

export COPYFILE_DISABLE=1
mkdir -p build
tmp=$(mktemp -d "$PWD/build/.flint.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

case "$action" in
  hls-build)
    sources=(hw/hls/MacInt8.{cpp,h} hw/hls/Int8Requantize.h hw/hls/MacCore.h
             scripts/vitis/*.sh scripts/vitis/*.tcl)
    if [[ ${NPU:-0} == 1 ]]; then
      sources+=(hw/hls/Npu.{cpp,h} hw/hls/NpuVectors.h)
    fi
    if [[ ${MIXED:-0} == 1 ]]; then
      fp32=third_party/onnx-mlir/src/Accelerators/MyAccel/Runtime
      sources+=("$fp32"/Conv{1x1,3x3}Kernel.{cpp,h})
    fi
    # Send only the server settings, never the Mac's .env.
    for name in MIXED NPU NPU_KIB NPU_CUS VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO KV260_KERNEL_CLOCK_HZ \
                VITIS_PROFILE; do
      printf 'export %s=%q\n' "$name" "${!name:-}"
    done > "$tmp/vitis.env"

    tar -czf "$tmp/sources.tar.gz" "${sources[@]}" -C "$tmp" vitis.env
    # The detached process inherits the lock until the build exits.
    ssh -- "$VITIS_HOST" 'set -e
      mkdir -p flint/hls
      cd flint/hls
      exec 9>lock
      flock -n 9 || { echo "HLS is busy. See make hls-logs." >&2; exit 1; }
      stage=$(mktemp -d upload.XXXXXX)
      trap "rm -rf \"$stage\"" EXIT
      tar -xzf - -C "$stage"
      if [ -f job/pid ]; then rm -rf job; fi
      mv -T "$stage" job
      trap - EXIT
      cd job
      nohup bash scripts/vitis/build.sh </dev/null >build.log 2>&1 &
      echo $! >pid' < "$tmp/sources.tar.gz"
    touch build/.hls-pending
    echo "HLS started. Use make hls-logs to follow it and make hls-fetch when done."
    ;;
  hls-logs)
    ssh -- "$VITIS_HOST" 'set -e
      test -f flint/hls/job/pid || { echo "Run make hls-build first." >&2; exit 1; }
      cd flint/hls/job
      tail -n 80 -f --pid="$(cat pid)" build.log
      test -f complete || { echo "HLS build failed." >&2; exit 1; }'
    ;;
  hls-fetch)
    ssh -- "$VITIS_HOST" 'set -e
      test -f flint/hls/job/pid || { echo "Run make hls-build first." >&2; exit 1; }
      cd flint/hls
      exec 9>lock
      flock -n 9 || { echo "HLS is still running. See make hls-logs." >&2; exit 1; }
      cd job
      test -f complete || { echo "HLS build failed. See make hls-logs." >&2; exit 1; }
      tar -czf - -C result .' > "$tmp/result.tar.gz"
    tar -xzf "$tmp/result.tar.gz" -C "$tmp"
    cp scripts/kv260/install.sh "$tmp/firmware/"
    tar -czf "$tmp/firmware.tar.gz" -C "$tmp/firmware" .
    if [[ -d build/reports ]]; then mv build/reports "$tmp/previous-reports"; fi
    mv "$tmp/reports" build/reports
    mv "$tmp/firmware.tar.gz" build/firmware.tar.gz
    rm -f build/.hls-pending
    echo "Firmware ready in build/firmware.tar.gz. Use make hls-deploy to activate it."
    ;;
  npu-run)
    shift
    .venv/bin/python -m scripts.npu compile "$@" --verify build/bus-input.bin --board-pair --out "$tmp"
    export AARCH64_SYSROOT=${AARCH64_SYSROOT:-build/aarch64-linux-jammy-sysroot}
    export AARCH64_XRT_ROOT=${AARCH64_XRT_ROOT:-toolchains/kv260-xrt-2.13.0}
    AARCH64_OUT_DIR="$tmp" ./scripts/mac/cross_compile.sh --npu
    result=$(mktemp -d build/npu-board.XXXXXX)
    mv "$tmp"/{program.flint,images.i8,plan.json,commands.txt,traffic.csv,expected.i8} "$result/"
    echo "Program, reference and board results in $result"
    tar -czf - -C "$tmp" npu_runner -C "$PWD/$result" program.flint images.i8 |
      ssh -- "$KV260_HOST" 'set -e
        fw=/lib/firmware/xilinx/flint
        read -r mode abi kib cus < "$fw/build-info"
        if [ "$abi" != npu-v1 ]; then
          echo "Expected NPU firmware. Build with NPU=1 and deploy first." >&2
          exit 2
        fi
        work=$(mktemp -d)
        trap "rm -rf \"$work\"" EXIT
        cd "$work"
        tar -xzf -
        unset XCL_EMULATION_MODE XRT_INI_PATH
        ./npu_runner "$fw/flint.xclbin" program.flint images.i8 "$kib" "$cus" >&2
        cat heads.i8' > "$result/actual.i8"
    cmp "$result/expected.i8" "$result/actual.i8"
    echo "PASS both frames on every NPU compute unit against ONNX Runtime"
    ;;
  mlir-build)
    export AARCH64_SYSROOT=${AARCH64_SYSROOT:-build/aarch64-linux-jammy-sysroot}
    export AARCH64_XRT_ROOT=${AARCH64_XRT_ROOT:-toolchains/kv260-xrt-2.13.0}
    export ONNX_MLIR_BIN=${ONNX_MLIR_BIN:-third_party/onnx-mlir/build-host-exact/Release/bin/onnx-mlir}
    export AARCH64_MODEL=${AARCH64_MODEL:-models/yolov5n-int8.onnx}
    .venv/bin/python scripts/yolo/plan_mac.py "$AARCH64_MODEL" "$tmp/planned.onnx"
    export AARCH64_MODEL="$tmp/planned.onnx"
    export MYACCEL_USE_XRT=1 ONNX_MLIR_DISABLE_RECOMPOSE=1
    AARCH64_OUT_DIR="$tmp" ./scripts/mac/cross_compile.sh
    cp scripts/kv260/run.sh scripts/kv260/xrt-*.ini "$tmp/"
    tar -czf "$tmp/runtime.tar.gz" -C "$tmp" yolo-myaccel-driver-aarch64 \
      yolov5n-myaccel-aarch64.so host_xrt_conv_test runtime-libs run.sh \
      xrt-host-profile.ini xrt-counters.ini xrt-profile.ini
    mv "$tmp/runtime.tar.gz" build/runtime.tar.gz
    echo "Runtime ready in build/runtime.tar.gz. Use make mlir-deploy to upload it."
    ;;
  hls-deploy|mlir-deploy)
    if [[ "$action" == hls-deploy ]]; then
      [[ ! -e build/.hls-pending ]] || { echo "Run make hls-fetch before deploying firmware." >&2; exit 2; }
      bundle=firmware
      producer=hls-fetch
    else
      bundle=runtime
      producer=mlir-build
    fi
    [[ -s build/$bundle.tar.gz ]] || { echo "Run make $producer first." >&2; exit 2; }
    ssh -- "$KV260_HOST" "dest=$bundle"'; set -e
      mkdir -p flint
      cd flint
      stage=$(mktemp -d "$dest.XXXXXX")
      trap "rm -rf \"$stage\"" EXIT
      tar -xzf - -C "$stage"
      if [ -d "$dest" ]; then
        rm -rf "$dest.previous"
        mv "$dest" "$dest.previous"
      fi
      mv "$stage" "$dest"' < "build/$bundle.tar.gz"
    if [[ "$action" == hls-deploy ]]; then
      ssh -t -- "$KV260_HOST" 'cd flint/firmware && bash install.sh'
    fi
    ;;
  probe|run|benchmark|profile)
    iterations=""
    summary='^YOLO_BENCHMARK '
    if [[ $action == benchmark || $action == profile ]]; then
      warmup=${WARMUP:-1}
      runs=${RUNS:-10}
      [[ $warmup =~ ^[0-9]+$ && $runs =~ ^[1-9][0-9]*$ ]] ||
        { echo "Use integer WARMUP >= 0 and RUNS >= 1." >&2; exit 2; }
      iterations=" $warmup $runs"
      if [[ ${ASYNC:-0} == 1 ]]; then
        [[ ${CPU:-0} != 1 && $runs -ge 2 ]] ||
          { echo "ASYNC=1 requires FPGA inference and RUNS >= 2." >&2; exit 2; }
        iterations+=" async"
        summary+='.* inflight=2 '
      fi
    fi
    if [[ ${CPU:-0} == 1 ]]; then
      case "$action" in
        run) action=cpu ;;
        benchmark) action=benchmark-cpu ;;
        profile) echo "Use make benchmark CPU=1 for CPU timings." >&2; exit 2 ;;
      esac
    fi
    input=/dev/null
    if [[ $action != probe ]]; then
      make -s .venv/.requirements
      image=${IMAGE:-samples/bus.jpg}
      input="$tmp/input.bin"
      .venv/bin/python scripts/yolo/preprocess_yolo.py "$image" "$input"
    fi
    save_results() {
      local result
      result=$(mktemp -d build/run.XXXXXX)
      mv "$tmp"/* "$result/"
      echo "Results saved to $result"
    }
    disable=0
    if [[ ${RESIDENCY:-1} == 0 ]]; then disable=1; fi
    ssh -- "$KV260_HOST" "cd flint/runtime && FLINT_DISABLE_RESIDENCY=$disable bash run.sh $action$iterations" < "$input" |
      tar -xzf - -C "$tmp" || {
        status=$?
        if [[ $action == profile && -f $tmp/run.log ]]; then save_results; fi
        exit "$status"
      }
    if [[ -n $iterations ]] && ! grep -q "$summary" "$tmp/run.log"; then
      echo "Missing requested benchmark summary. Rebuild and deploy the runtime." >&2
      exit 1
    fi
    if [[ $action != probe ]]; then
      .venv/bin/python scripts/yolo/postprocess_yolo.py "$image" "$tmp/output.bin"
    fi
    save_results
    ;;
esac
