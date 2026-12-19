# FLINT workflow

Run every command from the repository root on the **Mac**. It cross-compiles
the runtime with ONNX-MLIR and transfers bundles over SSH. The **Vitis server**
builds the FPGA image and the **KV260** runs inference. Only the Mac needs a
FLINT checkout and SSH access to both machines.

For a first deployment, follow [one-time setup](#one-time-setup) and
[build and run](#build-and-run).

## Everyday commands

Once both sides are deployed, rebuild only what changed.

| Task | Run on the Mac |
| --- | --- |
| Update the software | `make mlir-build mlir-deploy health run` |
| Start a hardware update | `make hls-build` |
| Finish the hardware update after Vitis succeeds | `make hls-fetch hls-deploy health probe run` |
| Run the sample | `make run` |
| Run your own image | `make run IMAGE=photo.jpg` |
| Run the same image on the KV260 CPU | `CPU=1 make run IMAGE=photo.jpg` |
| Collect an XRT profile | `make profile` |

**`make hls-deploy` interrupts anyone using the FPGA.** The Mac saves
tensors, logs and profiles from each run in a new `build/run.*/` directory.

## One-time setup

```sh
git submodule update --init --recursive
cp -n .env.example .env
```

Edit the ignored `.env` using the [example](../.env.example). Use SSH aliases or
`user@host` for `VITIS_HOST` and `KV260_HOST`. Keep authentication and ports
in `~/.ssh/config`. You can also export the variables instead of creating a
file. Each command checks its required settings before connecting.

- **Mac** — [Build MyAccel](build.md#build-myaccel) with AArch64 support,
  install Clang and LLD, then run `make sysroot-jammy`. Put a copy of the
  board's XRT headers and arm64 libraries under `toolchains/kv260-xrt-2.13.0/`
  or set `AARCH64_XRT_ROOT`. It needs `include/xrt/xrt_bo.h` or
  `include/xrt/xrt/xrt_bo.h` and `lib/libxrt_coreutil.so*`.
- **Vitis server** — Set `VITIS_SETTINGS`, `PLATFORM` and `DEVICE_TREE_REPO`
  to absolute paths on the server for Vitis 2022.1's `settings64.sh`, the
  [KV260 ispMipiRx_vcu_DP platform](https://github.com/Xilinx/kria-vitis-platforms/tree/xlnx_rel_v2022.1)
  `.xpfm` and the matching device-tree-xlnx checkout. The server also needs
  Vivado, XSCT, dtc, xclbinutil, bootgen, `flock` and GNU coreutils.
- **KV260** — Use the matching XRT, `libomp.so.5`, `xmutil` and `xbutil`.
  Firmware deployment needs sudo. The health check uses Python 3, GNU
  `timeout` and read access to `xmutil listapps`. Profiling needs GNU time.

## Build and run

The builds are independent. Start Vitis first so the two builds can overlap.

```sh
make hls-build          # Start a detached build on the Vitis server
make mlir-build         # Cross-compile INT8 YOLOv5n into build/runtime.tar.gz
make hls-logs           # Follow the remote build log
```

Once `make hls-build` returns, the remote job survives disconnects. Press
Ctrl-C to stop watching and run `make hls-logs` again to reconnect. Each Vitis
account keeps one job in `~/flint/hls/job`. Fetch the results before starting
another build.

### Fetch and deploy

After Vitis succeeds, fetch the results and deploy both bundles. If the
build is still running or failed, the fetch stops before firmware activation.

```sh
make hls-fetch hls-deploy   # Fetch reports and firmware, then activate it
make mlir-deploy            # Install the runtime under ~/flint/runtime
```

`make hls-fetch` downloads `build/firmware.tar.gz` and `build/reports/`.
The server builds the overlay and bitstream from the same link and checks
the kernel addresses. The board verifies the bundle's hashes before installing
it in `/lib/firmware/xilinx/flint`.

### Verify and run

```sh
make health probe run
```

Make stops at the first failed step.

1. `health` checks the active app, XRT and ZOCL versions, device readiness,
   firmware checksums and runtime libraries without loading an XCLBIN. It
   compares the kernel addresses with the live device tree and checks the
   loaded UUID when available. Repeat this check after a board reboot.
2. `probe` runs INT8 kernels and compares their outputs with a CPU reference.
3. `run` runs YOLOv5n on `samples/bus.jpg` and prints detections.

A mismatched bitstream, overlay and XCLBIN can hang the board during
`load_xclbin()`. Stop on a mismatch and restore the complete firmware bundle
from one Vitis link. The health check alone cannot identify the active bitstream.

## Hardware options

`make hls-build` builds INT8 1×1 and 3×3 kernels at 100 MHz.
`make hls-build MIXED=1` adds their FP32 equivalents. Set `KV260_KERNEL_CLOCK_HZ` to
change the clock or `VITIS_INCLUDE_6X6_STEM=1` to include the INT8 stem.

`make profile` collects the host XRT timeline. For hardware counters, use
`VITIS_PROFILE=counters make hls-build`, then `make hls-fetch hls-deploy` once
the build finishes. The optional
`VITIS_PROFILE=trace` image has an 8 KiB trace FIFO. Use `make probe` for a
short 3×3 trace on that image.
