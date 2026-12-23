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

fail() {
  echo "FLINT_ERROR stage=$action $2" >&2
  exit "$1"
}

require() {
  local name missing=""
  for name in "$@"; do
    [[ ${!name:-} =~ [^[:space:]] ]] || missing+=" $name"
  done
  if [[ -n $missing ]]; then
    fail 2 "Set$missing in .env or the environment (see .env.example)."
  fi
}

compile_bundle() {
  local stage=$1
  shift
  # Only advertise the final path after the staged files have been published.
  .venv/bin/python -m scripts.npu compile --kib "${SRAM_KIB:-256}" "$@" --host --out "$stage" |
    sed '/^FLINT_OUTPUT stage=compile /d'
}

lock_bundle() {
  # The calling subshell holds FD 9 on build/ across the copy or rename.
  python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
}

run_board() {
  printf '%s %s %s %s %s %s %s\n' "$action" "$warmup" "$runs" "$workers" "$source_count" "$period" "$compact" > "$tmp/request"
  tar -czf - -C scripts/kv260 run.sh xrt-host-profile.ini xrt-counters.ini xrt-profile.ini \
    -C "$tmp" npu_runner "$@" -C "$tmp" request |
    ssh -- "$KV260_HOST" 'set -e
      work=$(mktemp -d)
      trap "rm -rf \"$work\"" EXIT
      cd "$work"
      tar -xzf -
      bash run.sh' | tar -xzf - -C "$result"
}

action=$1
shift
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
  sysroot-jammy) exec python3 scripts/mac/fetch_sysroot.py ;;
  hls-deploy-setup)
    require KV260_HOST
    # Keep the terminal for sudo. Send trusted setup code from this checkout
    # directly to the remote shell, outside the firmware upload directory.
    setup=$(cat scripts/kv260/deploy-setup.sh)
    helper=$(cat scripts/kv260/deploy.py)
    exec ssh -t -- "$KV260_HOST" "sudo /bin/bash -s <<'FLINT_SETUP'
$setup
install_deployer <<'FLINT_HELPER'
$helper
FLINT_HELPER
FLINT_SETUP"
    ;;
  health)
    require KV260_HOST
    exec ssh -o ConnectTimeout=8 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
      -- "$KV260_HOST" 'timeout -k 3s 30s python3 -u -' < scripts/kv260/health.py
    ;;
  run-local|stream-local|compare-local|video-local|build) ;;
  hls-build|hls-relink)
    [[ ${SRAM_KIB:-256} =~ ^(256|512)$ && ${CUS:-1} =~ ^[12]$ ]] ||
      fail 2 "Use SRAM_KIB=256 or 512 and CUS=1 or 2."
    [[ -z ${MAC_CHANNELS:-} || $MAC_CHANNELS == 8 || ( $MAC_CHANNELS =~ ^(16|32)$ && ${CUS:-1} == 1 ) ]] ||
      fail 2 "Use MAC_CHANNELS=8, 16 or 32. CUS=2 requires 8 channels per CU."
    require VITIS_HOST VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO
    for name in VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO; do
      [[ ${!name} == /* ]] || fail 2 "$name must be an absolute path on the Vitis server."
    done
    strategy=${VITIS_STRATEGY:-default}
    if [[ $action == hls-relink && -z ${VITIS_STRATEGY:-} ]]; then
      strategy=Performance_ExplorePostRoutePhysOpt
    fi
    [[ $strategy =~ ^[A-Za-z][A-Za-z0-9_]*$ ]] || fail 2 "Invalid Vivado implementation strategy."
    ;;
  hls-logs|hls-fetch) require VITIS_HOST ;;
  hls-deploy|probe|run|stream|compare|video|benchmark|profile|tile-suite) require KV260_HOST ;;
  *) fail 2 "Unknown action. See make help." ;;
esac

export COPYFILE_DISABLE=1
mkdir -p build
tmp=$(mktemp -d "$PWD/build/.flint.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

case "$action" in
  hls-build|hls-relink)
    sources=(hw/hls/Npu.{cpp,h} hw/hls/ProgramBlock.h hw/hls/NpuVectors.h hw/hls/Int8Requantize.h hw/hls/MacCore.h
             scripts/vitis/*.sh scripts/vitis/*.tcl scripts/vitis/reports.py)
    # Send only the server settings, never the Mac's .env.
    for name in SRAM_KIB CUS MAC_CHANNELS VITIS_SETTINGS PLATFORM DEVICE_TREE_REPO KV260_KERNEL_CLOCK_HZ \
                VITIS_PROFILE; do
      printf 'export %s=%q\n' "$name" "${!name:-}"
    done > "$tmp/vitis.env"

    # The implementation strategy can change without recompiling the kernel.
    printf '%s %s\n' "$action" "$strategy" > "$tmp/link.request"
    tar -czf "$tmp/sources.tar.gz" "${sources[@]}" -C "$tmp" vitis.env link.request
    # The detached process inherits the lock until the build exits.
    ssh -- "$VITIS_HOST" 'set -e
      mkdir -p flint/hls
      cd flint/hls
      exec 9>lock
      flock -n 9 || { echo "FLINT_ERROR stage=hls-build HLS is busy. See make hls-logs." >&2; exit 1; }
      stage=$(mktemp -d upload.XXXXXX)
      trap "rm -rf \"$stage\"" EXIT
      tar -xzf - -C "$stage"
      read -r action strategy < "$stage/link.request"
      if [ "$action" = hls-relink ]; then
        (cd "$stage" && bash scripts/vitis/relink.sh ../job)
      fi
      if [ -f job/pid ]; then rm -rf job; fi
      mv -T "$stage" job
      trap - EXIT
      cd job
      nohup bash scripts/vitis/build.sh "$action" "$strategy" </dev/null >build.log 2>&1 &
      echo $! >pid' < "$tmp/sources.tar.gz"
    touch build/.hls-pending
    echo "FLINT_INFO stage=$action strategy=$strategy Started. Use make hls-logs to follow it and make hls-fetch when done."
    ;;
  hls-logs)
    ssh -- "$VITIS_HOST" 'set -e
      test -f flint/hls/job/pid || { echo "FLINT_ERROR stage=hls-logs Run make hls-build first." >&2; exit 1; }
      cd flint/hls/job
      tail -n 80 -f --pid="$(cat pid)" build.log
      test -f complete || { echo "FLINT_ERROR stage=hls-logs Build failed. Run make hls-fetch for partial reports." >&2; exit 1; }'
    ;;
  hls-fetch)
    ssh -- "$VITIS_HOST" 'set -e
      test -f flint/hls/job/pid || { echo "FLINT_ERROR stage=hls-fetch Run make hls-build first." >&2; exit 1; }
      cd flint/hls
      exec 9>lock
      flock -n 9 || { echo "FLINT_ERROR stage=hls-fetch HLS is still running. See make hls-logs." >&2; exit 1; }
      cd job
      if test -f complete; then
        tar -czf - -C result reports firmware
      else
        tar -czf - build.log -C result reports
      fi' > "$tmp/result.tar.gz"
    tar -xzf "$tmp/result.tar.gz" -C "$tmp"
    if [[ -s $tmp/reports/summary.txt ]]; then cat "$tmp/reports/summary.txt"; fi
    if [[ ! -d $tmp/firmware ]]; then
      # Never promote a partial bitstream or replace the last matching report set.
      touch build/.hls-pending
      mv "$tmp/build.log" "$tmp/reports/"
      if [[ -d build/failed-reports ]]; then mv build/failed-reports "$tmp/previous-failure"; fi
      mv "$tmp/reports" build/failed-reports
      fail 1 "Build failed. See build/failed-reports/ for diagnostics."
    fi
    cp "$tmp/firmware/SHA256SUMS" "$tmp/reports/SHA256SUMS"
    tar -czf "$tmp/firmware.tar.gz" -C "$tmp/firmware" .
    if [[ -d build/reports ]]; then mv build/reports "$tmp/previous-reports"; fi
    mv "$tmp/reports" build/reports
    mv "$tmp/firmware.tar.gz" build/firmware.tar.gz
    rm -f build/.hls-pending
    echo "FLINT_OUTPUT stage=hls-fetch path=build/reports"
    echo "FLINT_OUTPUT stage=hls-fetch path=build/firmware.tar.gz"
    echo "FLINT_INFO stage=hls-fetch Use make hls-deploy to activate the firmware."
    ;;
  hls-deploy)
    [[ ! -e build/.hls-pending && -s build/firmware.tar.gz ]] ||
      fail 2 "Run make hls-fetch before deploying firmware."
    # Keep binary data off the PTY. Never retry a failed activation.
    if ssh -T -- "$KV260_HOST" 'test -x /usr/local/sbin/flint-hls-deploy'; then
      ssh -T -- "$KV260_HOST" 'sudo -n /usr/local/sbin/flint-hls-deploy && xbutil examine' \
        < build/firmware.tar.gz
      exit 0
    elif [[ $? != 1 ]]; then
      fail 1 "Could not check the KV260 deployment helper."
    fi
    # Keep the interactive prompt on the terminal. Only firmware bytes go
    # through the remote file. Run the same helper directly from this checkout.
    helper=$(python3 -c 'import shlex, sys; print(shlex.quote(sys.stdin.read().rstrip()))' < scripts/kv260/deploy.py)
    archive=$(ssh -T -- "$KV260_HOST" 'set -e
      file=$(mktemp flint.XXXXXXXXXX)
      trap "rm -f \"$file\"" EXIT
      cat > "$file"
      echo "$file"
      trap - EXIT' < build/firmware.tar.gz)
    [[ $archive =~ ^flint\.[a-zA-Z0-9]{10}$ ]] || fail 1 "Invalid firmware upload path."
    ssh -t -- "$KV260_HOST" "trap 'rm -f $archive' EXIT
      sudo /usr/bin/python3 -I -c $helper < $archive && xbutil examine"
    ;;
  build)
    compile_bundle "$tmp/runtime" "$@"
    export AARCH64_SYSROOT=${AARCH64_SYSROOT:-build/aarch64-linux-jammy-sysroot}
    export AARCH64_XRT_ROOT=${AARCH64_XRT_ROOT:-toolchains/kv260-xrt-2.13.0}
    AARCH64_OUT_DIR="$tmp/runtime" ./scripts/mac/cross_compile.sh
    cp scripts/kv260/camera.py "$tmp/runtime/"
    (
      lock_bundle
      if [[ -d build/kv260 ]]; then mv build/kv260 "$tmp/previous"; fi
      if ! mv "$tmp/runtime" build/kv260; then
        [[ ! -d $tmp/previous ]] || mv "$tmp/previous" build/kv260
        exit 1
      fi
    ) 9<build
    echo "FLINT_OUTPUT stage=build path=build/kv260"
    ;;
  run-local|stream-local|compare-local|video-local|probe|run|stream|compare|video|benchmark|profile|tile-suite)
    [[ ${CPU:-0} == 0 ]] || fail 2 "Use make run-local for native inference."
    warmup=${WARMUP:-1}
    runs=${RUNS:-10}
    workers=1
    source_count=0
    period=0
    mode=${action%-local}
    detector=0
    case "$mode" in run|stream|compare|video) detector=1 ;; esac
    if [[ $mode == compare ]]; then
      runs=${RUNS:-3}
      [[ $warmup =~ ^[0-9]{1,6}$ && $runs =~ ^[1-9][0-9]{0,5}$ && ${ASYNC:-0} == 0 ]] ||
        fail 2 "Use WARMUP=0..999999, RUNS=1..999999 and ASYNC=0 for serial comparisons."
    fi
    compact=${COMPACT:-0}
    [[ $compact == 0 || ( $compact == 1 && ( $mode == run || $mode == stream ) ) ]] ||
      fail 2 "Use COMPACT=1 only for run or stream with compatible firmware."
    if [[ $mode == stream || $mode == video ]]; then
      period=${PERIOD_MS:-200}
      if [[ $mode == video ]]; then
        [[ -f ${VIDEO:-} ]] || fail 2 "Use VIDEO=path/to/clip.mp4."
        runs=${RUNS:-30}
        [[ $period =~ ^[1-9][0-9]{0,3}$ && $runs =~ ^[1-9][0-9]{0,5}$ && $runs != 1 ]] ||
          fail 2 "Use PERIOD_MS=1..9999 and RUNS=2..999999 for video."
      else
        [[ $period =~ ^(0|[1-9][0-9]{0,3})$ && $runs =~ ^[1-9][0-9]{0,5}$ ]] ||
          fail 2 "Use PERIOD_MS=0..9999 and RUNS=1..999999."
      fi
    fi
    if [[ $action == benchmark || $action == profile || $action == tile-suite ]]; then
      [[ $warmup =~ ^[0-9]{1,6}$ && $runs =~ ^[1-9][0-9]{0,5}$ && ${ASYNC:-0} =~ ^[01]$ ]] ||
        fail 2 "Use WARMUP=0..999999, RUNS=1..999999 and ASYNC=0 or 1."
      if [[ ${ASYNC:-0} == 1 ]]; then
        [[ $action != tile-suite ]] || fail 2 "The tile suite uses one CU. Set ASYNC=0."
        [[ $runs -ge 2 ]] || fail 2 "ASYNC=1 requires RUNS >= 2."
        workers=2
      fi
    fi
    bundle=$tmp
    if [[ $action != *-local ]]; then
      files=(npu_runner)
      if [[ $# -eq 0 && $action != tile-suite ]]; then
        files+=(program.flint commands.txt plan.json traffic.csv)
        if (( detector )); then
          files+=(detector.bin)
        else
          files+=(quantize.onnx decode.onnx reference.onnx)
        fi
      fi
      # Keep one build throughout image preparation, upload and verification.
      (lock_bundle && cd build/kv260 && test -x npu_runner && cp "${files[@]}" "$tmp/") 9<build ||
        fail 2 "Incomplete KV260 bundle. Run make build to refresh it."
    fi
    result=$(mktemp -d "$PWD/build/run.XXXXXX")
    printf 'FLINT_OUTPUT stage=%s path=%q\n' "$action" "$result"
    if [[ $action == tile-suite ]]; then
      run_board -C "$1" plans order images.i8 expected.i8
      exit 0
    fi
    # An explicit schedule overrides the compiled program just for this run.
    if [[ $action == *-local || $# -gt 0 ]]; then
      bundle="$tmp/program"
      compile_bundle "$bundle" "$@"
    fi
    cp "$bundle"/{program.flint,commands.txt,plan.json,traffic.csv} "$result/"
    image=${IMAGE:-samples/bus.jpg}
    options=()
    if (( detector )); then
      [[ -s $bundle/detector.bin ]] || fail 2 "Run make build to refresh the Arm detector."
      if [[ $mode == video ]]; then
        input=frames
        source_count=$(.venv/bin/python scripts/yolo/preprocess_yolo.py --video "$runs" "$period" -- "$VIDEO" "$tmp/$input")
        runs=$source_count
        options=("$runs" "$period")
      elif [[ $mode == stream ]]; then
        input=frames
        source_count=$(.venv/bin/python scripts/yolo/preprocess_yolo.py --frames "${RUNS:-999999}" "${FRAMES:-$image}" "$tmp/$input")
        if [[ -n ${FRAMES:-} && -z ${RUNS:-} ]]; then runs=$source_count; fi
        options=("$source_count" "$runs" "$period")
      else
        input=input.ppm
        .venv/bin/python scripts/yolo/preprocess_yolo.py --ppm "$image" "$tmp/$input"
        if [[ $mode == compare ]]; then options=("$warmup" "$runs"); fi
      fi
      inputs=(-C "$tmp" "$input" -C "$bundle" detector.bin)
    else
      if [[ $action == probe ]]; then options+=(--probe); fi
      .venv/bin/python -m scripts.npu.host prepare "$bundle" "$result" "$image" ${options[@]+"${options[@]}"}
      inputs=(images.i8)
    fi
    if [[ $action == *-local ]]; then
      if [[ $compact == 1 ]]; then options+=(--compact); fi
      runner=$PWD/build/npu/runner
      "$runner" native "$result/program.flint" "$tmp/$input" 512 1 "$mode" "$bundle/detector.bin" \
        ${options[@]+"${options[@]}"} 2>&1 |
        tee "$result/run.log" | sed '/^FLINT_DETECTION/d' >&2
    else
      run_board -C "$result" program.flint "${inputs[@]}"
    fi
    if [[ $mode == stream || $mode == video ]]; then
      grep -qx "FLINT_VERIFY stage=$mode status=pass frames=$runs sources=$source_count" "$result/run.log" ||
        fail 1 "Missing verified $mode results."
      if [[ $mode == video ]]; then
        .venv/bin/python -m scripts.yolo.video "$tmp/$input" "$result" "$period"
        printf 'FLINT_OUTPUT stage=video-report path=%q\n' "$result/video.html"
      fi
      exit 0
    fi
    if [[ $mode == compare ]]; then
      grep -qx "FLINT_VERIFY stage=compare status=pass pairs=$((10#$warmup + runs))" "$result/run.log" ||
        fail 1 "Missing verified comparison. Run make build to refresh the runner."
    fi
    if [[ $mode == run || $mode == compare ]]; then
      .venv/bin/python -m scripts.yolo.report "$tmp/$input" "$result" "$mode"
      grep '^FLINT_DETECTION' "$result/run.log"
      printf 'FLINT_OUTPUT stage=detections path=%q\n' "$result/detections.svg"
      if [[ $mode == compare ]]; then
        printf 'FLINT_OUTPUT stage=comparison path=%q\n' "$result/comparison.html"
      fi
      exit 0
    fi
    if [[ $action == benchmark || $action == profile ]]; then
      batches=$(( (runs + workers - 1) / workers ))
      expected="runs=$runs warmup=$((10#$warmup)) inflight=$workers batches=$batches"
      number='[0-9]+[.][0-9]+'
      metrics="total_ms=$number fps=$number batch_p50_ms=$number batch_p95_ms=$number"
      grep -Eq "^FLINT_BENCHMARK $expected $metrics$" "$result/run.log" ||
        fail 1 "Missing or invalid benchmark results. Run make build to refresh the runner."
    fi
    .venv/bin/python -m scripts.npu.host finish "$bundle" "$result" "$image" ${options[@]+"${options[@]}"}
    ;;
esac
