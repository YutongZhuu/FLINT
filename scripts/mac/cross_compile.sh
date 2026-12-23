#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ ${1:-} == --check ]]; then
  # Ignore deployment paths when checking against Ubuntu's packaged XRT.
  unset AARCH64_TARGET AARCH64_GCC_TOOLCHAIN AARCH64_GCC_LIB_DIR AARCH64_TARGET_LIB_DIR AARCH64_XRT_INCLUDE_DIR
  AARCH64_OUT_DIR=build/arm-check
  AARCH64_SYSROOT=$PWD/$AARCH64_OUT_DIR/sysroot
  AARCH64_XRT_ROOT=$AARCH64_SYSROOT/usr
  AARCH64_XRT_LIB_DIR=$AARCH64_XRT_ROOT/lib/aarch64-linux-gnu
fi

target=${AARCH64_TARGET:-aarch64-unknown-linux-gnu}
sysroot=${AARCH64_SYSROOT:-}
clang=${CLANG:-clang}
clangxx=${CLANGXX:-clang++}
lld=${LLD:-}
out_dir=${AARCH64_OUT_DIR:-build}
gcc_toolchain=${AARCH64_GCC_TOOLCHAIN:-$sysroot/usr}
target_lib_dir=${AARCH64_TARGET_LIB_DIR:-$sysroot/usr/lib/aarch64-linux-gnu}
if [ -z "$sysroot" ]; then
  cat >&2 <<'EOF'
FLINT_ERROR stage=build AARCH64_SYSROOT is not set.

Set it to a Linux/aarch64 sysroot, for example:

  export AARCH64_SYSROOT=/path/to/aarch64-linux-sysroot

The sysroot must contain target headers, libc, libm, libstdc++, startup files,
and the Linux dynamic linker for aarch64.
EOF
  exit 2
fi

if [ ! -d "$sysroot" ]; then
  echo "FLINT_ERROR stage=build AARCH64_SYSROOT does not exist: $sysroot" >&2
  exit 2
fi

if [ -n "${AARCH64_GCC_LIB_DIR:-}" ]; then
  gcc_lib_dir=$AARCH64_GCC_LIB_DIR
else
  gcc_lib_dir=$(find "$sysroot/usr/lib/gcc/aarch64-linux-gnu" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -V | tail -n 1 || true)
  if [ -z "$gcc_lib_dir" ]; then
    echo "FLINT_ERROR stage=build could not find GCC runtime directory under $sysroot/usr/lib/gcc/aarch64-linux-gnu" >&2
    exit 2
  fi
fi

if [ -z "$lld" ]; then
  if command -v ld.lld >/dev/null 2>&1; then
    lld=$(command -v ld.lld)
  elif [[ -x toolchains/mlir/bin/ld.lld ]]; then
    lld=$PWD/toolchains/mlir/bin/ld.lld
  elif [ -x /opt/homebrew/bin/ld.lld ]; then
    lld=/opt/homebrew/bin/ld.lld
  elif [ -x /usr/local/bin/ld.lld ]; then
    lld=/usr/local/bin/ld.lld
  else
    lld=lld
  fi
fi
linker_flag="-fuse-ld=$lld"

target_flags=(--target="$target" --sysroot="$sysroot" --gcc-toolchain="$gcc_toolchain"
  -B"$gcc_lib_dir" -B"$target_lib_dir")
mkdir -p "$out_dir/aarch64"
if ! printf 'int main(void) { return 0; }\n' | \
  "$clang" "${target_flags[@]}" "$linker_flag" \
    -x c -Wl,--no-undefined -o "$out_dir/aarch64/probe" - >/dev/null 2>&1; then
  cat >&2 <<EOF
FLINT_ERROR stage=build clang cannot link a trivial $target program with this sysroot.

Check that AARCH64_SYSROOT points at a complete Linux/aarch64 sysroot and that
lld is available. Current values:

  CLANG=$clang
  LLD=$lld
  AARCH64_TARGET=$target
  AARCH64_SYSROOT=$sysroot
  AARCH64_GCC_TOOLCHAIN=$gcc_toolchain
  AARCH64_GCC_LIB_DIR=$gcc_lib_dir
EOF
  exit 2
fi
rm -f "$out_dir/aarch64/probe"

xrt_root=${AARCH64_XRT_ROOT:-${XILINX_XRT:-}}
xrt_include_dir=${AARCH64_XRT_INCLUDE_DIR:-}
xrt_lib_dir=${AARCH64_XRT_LIB_DIR:-}

if [ -z "$xrt_include_dir" ] && [ -n "$xrt_root" ]; then
  if [ -f "$xrt_root/include/xrt/xrt/xrt_bo.h" ]; then
    xrt_include_dir="$xrt_root/include/xrt"
  else
    xrt_include_dir="$xrt_root/include"
  fi
fi
if [ -z "$xrt_lib_dir" ] && [ -n "$xrt_root" ]; then
  xrt_lib_dir="$xrt_root/lib"
fi
if [ -z "$xrt_include_dir" ] && [ -d "$sysroot/usr/include/xrt" ]; then
  xrt_include_dir="$sysroot/usr/include"
fi
if [ -z "$xrt_lib_dir" ]; then
  for candidate in "$sysroot/usr/lib/aarch64-linux-gnu" "$sysroot/usr/lib"; do
    if [ -e "$candidate/libxrt_coreutil.so" ] || [ -e "$candidate/libxrt_coreutil.a" ]; then
      xrt_lib_dir=$candidate
      break
    fi
  done
fi

if [ -z "$xrt_include_dir" ] || [ ! -f "$xrt_include_dir/xrt/xrt_bo.h" ]; then
  cat >&2 <<EOF
FLINT_ERROR stage=build XRT headers were not found.

Set one of:

AARCH64_XRT_ROOT=/path/to/aarch64/xrt
AARCH64_XRT_INCLUDE_DIR=/path/to/include

The include directory must contain xrt/xrt_bo.h.
EOF
  exit 2
fi

if [ -z "$xrt_lib_dir" ] || { [ ! -e "$xrt_lib_dir/libxrt_coreutil.so" ] && [ ! -e "$xrt_lib_dir/libxrt_coreutil.a" ]; }; then
  cat >&2 <<EOF
FLINT_ERROR stage=build libxrt_coreutil was not found.

Set one of:

AARCH64_XRT_ROOT=/path/to/aarch64/xrt
AARCH64_XRT_LIB_DIR=/path/to/lib
EOF
  exit 2
fi

xrt_compile_flags=(-I"$xrt_include_dir")
xrt_link_flags=(-L"$xrt_lib_dir"
  -lxrt_coreutil -pthread)
"$clangxx" "${target_flags[@]}" -std=c++17 -O2 "$linker_flag" \
  "${xrt_compile_flags[@]}" -ffp-contract=off -Ihw/hls driver/npu_runner.cpp driver/Detector.cpp \
  -Wl,-rpath-link,"$target_lib_dir" "${xrt_link_flags[@]}" \
  -Wl,--no-as-needed "$sysroot/lib/aarch64-linux-gnu/libm.so.6" -Wl,--as-needed \
  -o "$out_dir/npu_runner"
