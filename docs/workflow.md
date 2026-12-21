# KV260 workflow

Run commands from the FLINT repository root on the Mac. The Vitis server
builds the FPGA image. The Mac compiles the program and Arm runner, prepares
images and decodes results. The KV260 runs the complete INT8 program.

## One-time setup

```sh
cp -n .env.example .env
```

Set `VITIS_HOST` and `KV260_HOST` to SSH aliases or `user@host` in
[.env](../.env.example). Keep SSH keys and jump hosts in `~/.ssh/config`.
Values in `.env` take precedence over exported variables.

- **Mac** — Install Make, Bash, Clang, LLD and Python 3 with venv and pip.
  Run `make sysroot-jammy`. Copy the board's XRT headers and Arm libraries
  to `toolchains/kv260-xrt-2.13.0/` or set `AARCH64_XRT_ROOT`. Include
  `include/xrt/xrt_bo.h` (or `include/xrt/xrt/xrt_bo.h`) and
  `lib/libxrt_coreutil.so`. If it's a symlink, copy its target too.
- **Vitis server** — Set `VITIS_SETTINGS`, `PLATFORM` and `DEVICE_TREE_REPO`
  to absolute paths on the server for Vitis 2022.1's `settings64.sh`, the
  [KV260 ispMipiRx_vcu_DP platform](https://github.com/Xilinx/kria-vitis-platforms/tree/xlnx_rel_v2022.1)
  `.xpfm` and matching device-tree-xlnx checkout. The server also needs
  Vivado, XSCT, dtc, xclbinutil, bootgen, `flock` and GNU coreutils.
- **KV260** — Install the matching XRT runtime, `xmutil` and `xbutil`.
  Firmware deployment needs sudo. Health checks use Python 3, GNU
  `timeout` and read access to `xmutil listapps`. Profiling needs GNU time.

### Optional passwordless firmware deployment

For a trusted board administrator, run this once from the Mac after setting
`KV260_HOST`. Have the board account's sudo password ready.

```sh
make hls-deploy-setup
```

Setup installs a root-owned helper at `/usr/local/sbin/flint-hls-deploy`
and a `visudo`-checked rule in `/etc/sudoers.d/flint-hls-deploy` for the
SSH account's UID. The [sudoers rule](https://man7.org/linux/man-pages/man5/sudoers.5.html)
permits only that helper with no arguments.
Setup leaves the active firmware alone. Rerun it to update the helper.

`make hls-deploy` then streams the archive to the helper using `sudo -n`.
SSH authentication still applies. Boards without the helper keep the
interactive sudo prompt. The helper checks the FLINT file list, metadata
and SHA-256 manifest before unloading the FPGA. It ignores the archive's
interactive installer. If activation fails it attempts to reload the
previous FLINT image.

**Only grant this to an account you trust to program the FPGA and load
device tree overlays.** The manifest detects corruption. Anyone who can
submit firmware can also generate matching checksums. To restore interactive
deployment, remove the rule first, then the helper, on the KV260.

```sh
sudo rm /etc/sudoers.d/flint-hls-deploy
sudo rm /usr/local/sbin/flint-hls-deploy
```

## Build and run

```sh
make test
make hls-build build hls-logs hls-fetch
```

`hls-build` starts a detached job. While it runs, `build` compiles the
model and cross-compiles the runner locally into `build/kv260/`.
`hls-logs` waits for completion. If disconnected, use `make hls-logs hls-fetch`
to resume. Fetch the results before starting another job, which replaces
`~/flint/hls/job`. The firmware archive and reports land in
`build/firmware.tar.gz` and `build/reports/`.

Review routed timing, utilization, inferred AXI bursts and the MAC loop
interval using the [hardware notes](npu-hardware.md). **Deployment
interrupts other FPGA users.** When the board is available, run

```sh
make hls-deploy health probe run
make probe SIM_ARGS='--order chain --pin 16'
make run IMAGE=path/to/photo.jpg
```

- `hls-deploy` installs and activates the firmware under
  `/lib/firmware/xilinx/flint`.
- `health` checks the active application, XRT and ZOCL versions, device
  access, firmware checksums, kernel addresses and the loaded UUID if
  available. It leaves the XCLBIN unloaded if it was unloaded.
- `probe` tests the image and its intensity inverse on every CU, checks
  raw heads against the simulator and compares all decoded floats with
  ONNX Runtime. The pinned schedule checks SRAM reuse on the second frame.
- `run` processes one image on CU 1. Each board command stages a fresh
  runner, program and inputs in a temporary directory. The directory is
  removed on exit. Updating software requires only `make build`.
  Result directories are described in [Compilation and inference](build.md).

## Configuration

The default firmware has two compute units with 256 KiB of SRAM each.
Set `CUS=1` to reduce resource use. To use a larger scratchpad, keep
the firmware and program capacity in sync. For example

```sh
make hls-build build hls-logs hls-fetch CUS=1 SRAM_KIB=512
make hls-deploy health
make probe SIM_ARGS='--kib 512 --order chain --policy reuse --rows 32'
```

`SIM_ARGS` on `build` sets the saved schedule. On `run`, `probe`,
`benchmark` or `profile` it compiles a temporary replacement from compiler
defaults plus the supplied arguments. Use `--kib 512` explicitly for a
512 KiB override. A smaller program also runs on larger hardware. Firmware
options also include `KV260_KERNEL_CLOCK_HZ` (default 100000000) and
`VITIS_PROFILE`.

## Benchmark and profile

```sh
make benchmark WARMUP=2 RUNS=30
make benchmark ASYNC=1 WARMUP=2 RUNS=30
make profile ASYNC=1 WARMUP=1 RUNS=10
```

The runner uploads the program once per process. One cold batch and
`WARMUP` additional batches precede the timed interval. The default batch
has one frame. `ASYNC=1` submits two independent CU launches before waiting.
It requires two CUs and at least two measured frames. `RUNS` counts total
measured frames. An odd count ends with one frame. All frames use the same
image and the runner checks each result against the first.

`YOLO_BENCHMARK` reports aggregate FPS and median and p95 **batch**
latencies. Timing covers writes, synchronization, launch, completion and
head readback. It excludes program setup, result comparison, SSH and Mac
preprocessing and decoding. For XRT counter totals include cold and warmup
frames, giving `(1 + WARMUP) * inflight + RUNS` launches.

`make profile` records native XRT calls and GNU time output. For device
counters build with `make hls-build VITIS_PROFILE=counters` then fetch and
deploy the image. For a short device trace use `VITIS_PROFILE=trace` and
`make profile WARMUP=0 RUNS=1`. The small trace FIFO can overflow on a
long run. Inspect `profile/` inside the result directory. Use an
uninstrumented image for throughput measurements.

`make clean` removes build outputs and preserves the sysroot, package
cache and Python environment.
