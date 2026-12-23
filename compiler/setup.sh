#!/usr/bin/env bash
# One-time Apple Silicon setup, entirely inside the checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  echo 'For other platforms set MLIR_PREFIX and ORT_PREFIX as described in docs/compiler.md.' >&2
  exit 1
fi

mkdir -p build toolchains
fetch() {
  local file=$1 sum=$2 url=$3
  curl --fail --location --silent --show-error --retry 2 "$url" -o "$file"
  printf '%s  %s\n' "$sum" "$file" | shasum -a 256 --check
}

if [[ ! -x toolchains/mlir/bin/mlir-tblgen || ! -f toolchains/mlir/lib/libonnx.dylib ||
      ! -x toolchains/mlir/bin/ld.lld ]]; then
  action=create
  if [[ -e toolchains/mlir ]]; then
    if [[ -L toolchains/mlir || ! -d toolchains/mlir/conda-meta ]]; then
      echo 'Existing toolchains/mlir is incomplete. See docs/compiler.md for custom prefixes.' >&2
      exit 1
    fi
    action=install
  fi
  fetch build/micromamba.tar.bz2 9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f \
    https://micro.mamba.pm/api/micromamba/osx-arm64/2.10.0
  tar -xjf build/micromamba.tar.bz2 -C build bin/micromamba
  build/bin/micromamba "$action" --yes --no-rc --root-prefix "$PWD/build/mamba" \
    --prefix "$PWD/toolchains/mlir" -c conda-forge \
    mlir=20.1.8 llvmdev=20.1.8 lld=20.1.8 libonnx=1.24.0
fi

# Use the official CPU kernels for parity with the Python reference wheel.
if [[ ! -f toolchains/onnxruntime/lib/libonnxruntime.1.19.2.dylib ]]; then
  fetch build/onnxruntime.tgz 370c49770e2e1f243e17c7b227bb7f4b3da793b847d02f38016dc0e46c30fbe1 \
    https://github.com/microsoft/onnxruntime/releases/download/v1.19.2/onnxruntime-osx-arm64-1.19.2.tgz
  mkdir -p toolchains/onnxruntime
  tar -xzf build/onnxruntime.tgz -C toolchains/onnxruntime --strip-components 1
fi
