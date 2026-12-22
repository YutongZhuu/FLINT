#!/usr/bin/env bash
# Only make hls-deploy switches the active application.
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
root=/lib/firmware/xilinx
stage=$(sudo mktemp -d "$root/.flint.XXXXXX")
trap 'sudo rm -rf "$stage"' EXIT
sudo install -m 0644 flint.bit.bin flint.dtbo flint.xclbin shell.json build-info SHA256SUMS "$stage/"
sudo chmod 0755 "$stage"
sudo xmutil listapps
sudo xmutil unloadapp
sudo rm -rf "$root/.flint.previous"
if [[ -d "$root/flint" ]]; then sudo mv "$root/flint" "$root/.flint.previous"; fi
sudo mv "$stage" "$root/flint"
trap - EXIT
sudo xmutil loadapp flint
sudo xmutil listapps
echo "FLINT_INFO stage=hls-deploy Activated firmware."
xbutil examine
