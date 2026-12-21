# FLINT workflow

Run everything from the repository root on the **Mac**. It cross-compiles the
runtime and [transfers bundles over SSH](../scripts/flint.sh). The **Vitis server**
builds the FPGA image. The **KV260** runs inference.

For a first deployment, start with [one-time setup](#one-time-setup).

For the experimental `NPU=1` firmware, follow the
[NPU board check](npu-hardware.md#build-and-check-on-the-kv260).
The remaining instructions here target the default dual MAC image.

**Upgrading to the dual MAC image requires both builds.** The new runtime
expects `mac-v3` firmware. Follow [Build and run](#build-and-run) before
mixing independent updates. The 6×6 stem is now included by default.

## Everyday commands

Update hardware and software independently while the kernel interface stays
the same. If kernel names, argument order or data types change, update both
and follow [Build and run](#build-and-run).

| Task | Run on the Mac |
| --- | --- |
| Update the software | `make mlir-build mlir-deploy health run` |
| Start a hardware update | `make hls-build` |
| Finish after Vitis succeeds | `make hls-fetch hls-deploy health probe run` |
| Check the board after reboot | `make health` |
| Run the sample or another image | `make run` or `make run IMAGE=photo.jpg` |
| Run on the KV260 CPU | `make run CPU=1 IMAGE=photo.jpg` |
| Measure warm inference | `make benchmark` or `make benchmark CPU=1` |
| Overlap two independent frames | `make benchmark ASYNC=1` |
| Collect an XRT profile | `make profile` (see [hardware options](#hardware-options)) |

**`make hls-deploy` interrupts anyone using the FPGA.** Each successful run
prints the Mac directory (`build/run.*/`) containing its results.

## One-time setup

```sh
git submodule update --init --recursive
cp -n .env.example .env
```

Edit `.env` using the [example](../.env.example). Set `VITIS_HOST` and
`KV260_HOST` to SSH aliases or `user@host`. Keep keys and ports in
`~/.ssh/config`. Values in `.env` take precedence over exported variables.

- **Mac** — Install Clang, LLD and Python 3 with venv and pip.
  [Build MyAccel](build.md#build-myaccel) with AArch64 support and run
  `make sysroot-jammy`. Copy the board's XRT headers and arm64 libraries to
  `toolchains/kv260-xrt-2.13.0/` or set `AARCH64_XRT_ROOT`. Include
  `include/xrt/xrt_bo.h` (or `include/xrt/xrt/xrt_bo.h`) and
  `lib/libxrt_coreutil.so`. If it's a symlink, copy its target too.
- **Vitis server** — Set `VITIS_SETTINGS`, `PLATFORM` and `DEVICE_TREE_REPO`
  to absolute paths on the server for Vitis 2022.1's `settings64.sh`, the
  [KV260 ispMipiRx_vcu_DP platform](https://github.com/Xilinx/kria-vitis-platforms/tree/xlnx_rel_v2022.1)
  `.xpfm` and the matching device-tree-xlnx checkout. The server also needs
  Vivado, XSCT, dtc, xclbinutil, bootgen, `flock` and GNU coreutils.
- **KV260** — Use the matching XRT, `libomp.so.5`, `xmutil` and `xbutil`.
  Firmware deployment needs sudo. The health check uses Python 3, GNU
  `timeout` and read access to `xmutil listapps`. Profiling needs GNU time.

## Build and run

Start Vitis first so MLIR can build while Vitis runs.

```sh
make hls-build    # Upload sources and start Vitis in the background
make mlir-build   # Cross-compile INT8 YOLOv5n into build/runtime.tar.gz
make hls-logs     # Follow the remote log
```

The Vitis job survives disconnects. Ctrl-C stops watching the log.
Reconnect with `make hls-logs`. Fetch the results before starting another
build, which replaces `~/flint/hls/job` on the server.

Once both builds succeed, deploy and verify in order. Make stops on the
first error, including a failed or unfinished Vitis build.

```sh
make hls-fetch hls-deploy mlir-deploy health probe run
```

`hls-fetch` downloads `build/firmware.tar.gz` and `build/reports/` to the Mac.
On the KV260, `hls-deploy` activates the firmware in `/lib/firmware/xilinx/flint`
and `mlir-deploy` installs the runtime in `~/flint/runtime`.

1. `health` checks the active app, device access, XRT and ZOCL major/minor
   versions, runtime libraries and firmware checksums **without loading an
   XCLBIN**. It compares kernel addresses against the live device tree and
   checks the loaded UUID when available.
2. `probe` checks 1×1, 3×3 and 6×6 outputs on each MAC instance against a CPU
   reference. The trace image runs only one short 3×3 case.
3. `run` prints YOLOv5n detections for `samples/bus.jpg`.

A mismatched bitstream, overlay and XCLBIN can hang the board during
`load_xclbin()`. Stop on a mismatch and restore the complete firmware bundle
from one Vitis link. The health check alone cannot identify the active bitstream.

`make benchmark` times one cold graph call separately, then reports median,
p95 and mean after `WARMUP=1` and `RUNS=10` by default. It rejects unexpected
CPU fallback. With `ASYNC=1`, use at least one warmup to initialize both
instances and at least two timed frames. Compare wall-clock FPS across
modes. Use `make profile` for XRT traces, which add timing overhead.
Use `RESIDENCY=0` for a [host transfer baseline](residency.md).
See the [MAC validation steps](mac.md#hardware-validation) for what to collect.

## Hardware options

`make hls-build` targets two instances of `mac_i8` at 100 MHz.
Append options to that command before deploying the new image.

- `MIXED=1` adds FP32 kernels. The default MLIR model stays INT8.
- `KV260_KERNEL_CLOCK_HZ` sets the clock frequency in Hz.
- `VITIS_PROFILE=counters` adds hardware counters to the host timeline from `make profile`.
- `VITIS_PROFILE=trace` supports a short 3×3 trace via `make probe`.
  `make profile` rejects this image.
