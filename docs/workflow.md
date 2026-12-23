# KV260 workflow

Run commands from the FLINT repository root on the Mac. The Vitis server
builds the FPGA image. The Mac compiles the program and Arm runner. The
KV260 CPU prepares RGB frames and decodes the FPGA's INT8 results.

## One-time setup

```sh
cp -n .env.example .env
```

Set `VITIS_HOST` and `KV260_HOST` to SSH aliases or `user@host` in
[.env](../.env.example). Keep SSH keys and jump hosts in `~/.ssh/config`.
Values in `.env` take precedence over exported variables.

- **Mac** — Install Make, Bash, Clang and Python 3.9–3.12 with venv and pip.
  The [MLIR compiler setup](compiler.md) includes LLD. For a custom
  linker set `LLD` to its path. Run `make sysroot-jammy` for deployment.
  Copy the board's XRT headers and Arm libraries
  to `toolchains/kv260-xrt-2.13.0/` or set `AARCH64_XRT_ROOT`. Include
  `include/xrt/xrt_bo.h` (or `include/xrt/xrt/xrt_bo.h`) and
  `lib/libxrt_coreutil.so`. If it's a symlink, copy its target too.
- **Vitis server** — Set `VITIS_SETTINGS`, `PLATFORM` and `DEVICE_TREE_REPO`
  to absolute paths on the server for `settings64.sh`, the KV260 platform
  `.xpfm` and matching device-tree-xlnx checkout. The [validated build](npu-hardware.md#verified-kv260-configuration)
  used Vitis 2024.2. The server also needs
  Vivado, XSCT, dtc, xclbinutil, bootgen, Python 3.6+ (standard library),
  `flock` and GNU coreutils.
- **KV260** — Install the matching XRT runtime, `xmutil` and `xbutil`.
  Firmware deployment needs sudo. Health checks use Python 3, GNU
  `timeout` and read access to either `xmutil listapps` or the active
  overlay in configfs. Profiling needs GNU time.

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
SSH authentication still applies. Boards without the installed helper
run the same code from the checkout with an interactive sudo prompt.
Both paths check the six firmware files, metadata and SHA-256 manifest
before unloading the FPGA. If activation fails, the helper attempts to
reload the previous FLINT image.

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

Every build collects synthesis and routing reports, including the default
build with XRT counters disabled. `make hls-fetch` prints the summary and
saves it as `build/reports/summary.txt`. If the job fails, run
`make hls-fetch` separately before starting another build. It saves the
available reports and build log under `build/failed-reports/`, exits with
an error and keeps deployment blocked until a successful fetch. If Vitis
emits `dr_timing_summary.rpt` on link failure, the fetch saves it as
`timing_summary.rpt` and the summary identifies any clocks that missed setup.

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
  raw FPGA outputs against the simulator and compares all decoded floats with
  ONNX Runtime. The pinned schedule checks SRAM reuse on the second frame.
- `run` sends original RGB pixels to the Arm detector and uses CU 1.
  Each board command stages a fresh
  runner, program and inputs in a temporary directory. The directory is
  removed on exit. Updating software requires only `make build`.
  Result directories are described in [Compilation and inference](build.md).

### Retry timing closure

After fetching a failed link, keep the same Vitis host, paths, build settings
and kernel sources. Use `hls-relink` to skip HLS compilation and try a fresh
Vivado implementation. For the one-CU 200 MHz counter build, run

```sh
make hls-relink hls-logs hls-fetch CUS=1 MAC_CHANNELS=16 SRAM_KIB=256 KV260_KERNEL_CLOCK_HZ=200000000 VITIS_PROFILE=counters
```

The retry defaults to `Performance_ExplorePostRoutePhysOpt`. A regular
`hls-build` keeps the tool default. Set `VITIS_STRATEGY` on either target to
choose a [Vivado implementation strategy](https://docs.amd.com/r/2024.2-English/ug904-vivado-implementation/Implementation-Strategy-Descriptions)
or use `VITIS_STRATEGY=default` for the tool default. Check the action and
strategy in `FLINT_BUILD`. A retry reuses only the compiled kernel and
synthesis reports from the last remote job. Linking, timing checks and
firmware packaging run again. Fetch any diagnostics before the next attempt.

If the kernel or its checksum list is missing or inconsistent, the retry
stops before replacing the job. The [200 MHz build command](npu-hardware.md#verified-kv260-configuration)
rebuilds the firmware and runner with the same implementation strategy.

For a retry, repeat the original settings including any explicit `MAC_CHANNELS`.
Use a fresh build after changing the width, CU count or kernel sources.
Changes to the Vitis installation or platform files in place also require a
fresh build because the retry checks their configured paths.

## Configuration

The default firmware has one compute unit with 256 KiB of SRAM.
Its [MAC array](mac.md) processes 16 output channels in parallel.
`make hls-build MAC_CHANNELS=8` keeps the pipeline and halves the array width.
`make hls-build CUS=2` builds two 8-channel units for independent frames.
Single-CU firmware also supports an experimental `MAC_CHANNELS=32`.
The build summary records the width per CU. All widths use the same
FLNT program. See [pipeline profiling](npu-hardware.md#profile-the-pipeline)
for the local CPU benchmark, stage counts and RTL co-simulation.

To use a larger scratchpad, keep the firmware and program capacity in sync.

```sh
make hls-build build hls-logs hls-fetch SRAM_KIB=512
make hls-deploy health
make probe SIM_ARGS='--kib 512 --order chain --policy reuse --rows 32'
```

`make build` defaults to untiled inference. Tiling, `profile-suite` and
`tile-suite` need firmware built with convolution channel strides.
The [verified untiled bitstream](npu-hardware.md#verified-kv260-configuration)
rejects those commands with `BadGeometry`. To enable tiling after updating
firmware, use `make build SIM_ARGS='--rows 64'`. On `run`, `probe`, `stream`,
`benchmark` or `profile`, `SIM_ARGS` compiles a temporary replacement from compiler
defaults plus the supplied arguments. Use `--kib 512` explicitly for a
512 KiB override. A smaller program also runs on larger hardware. Firmware
options also include `KV260_KERNEL_CLOCK_HZ` (default 100000000) and
`VITIS_PROFILE`.

## Reading FLINT output

FLINT prefixes each record with `FLINT_<EVENT>`. Performance records use
space-separated `key=value` fields. Times use milliseconds (`_ms`), routed
slack uses nanoseconds (`_ns`) and transfer counts use bytes (`_bytes`).
SRAM budgets use `_kib`. Paths and labels with spaces use shell quoting.
For diagnostics, `FLINT_INFO`, `FLINT_WARN` and `FLINT_ERROR` give the stage
and a human-readable message.

| Record | What to check |
| --- | --- |
| `FLINT_OUTPUT` | The final path to the build, report or run directory |
| `FLINT_BUILD` | CU count, MAC output channels per CU, SRAM per CU, profiling mode and requested clock |
| `FLINT_PIPELINE` | Stage work counts, useful lanes and the modeled convolution floor at 200 MHz |
| `FLINT_CPU` | Host OS, CPU architecture, ONNX Runtime thread setting and warm INT8 graph latency |
| `FLINT_PLAN`, `FLINT_COMPUTE`, `FLINT_SWEEP` | Schedule, MAC count and useful MACs per modeled DDR byte |
| `FLINT_MEMORY`, `FLINT_TRAFFIC`, `FLINT_DDR`, `FLINT_SPILL`, `FLINT_SRAM` | Compiler estimates per frame. DDR totals include commands and constants. |
| `FLINT_FIRMWARE` | Profile, ABI, SRAM, CU count and SHA-256 digest of the XCLBIN at health check or launch |
| `FLINT_PROGRAM`, `FLINT_IO` | One-time program upload and per-frame input, head and status sizes |
| `FLINT_CU`, `FLINT_BATCH` | Per-CU status and elapsed time for the cold batch and the probe's second batch |
| `FLINT_FRAME` | RGB preparation, XRT batch, detection decoding and total host time in milliseconds. Excludes device setup and SSH. |
| `FLINT_COMPARE`, `FLINT_SPEEDUP` | Mean serial stage and frame times per engine, FPS and the board-only CPU to FPGA frame-time ratio. |
| `FLINT_STREAM` | Delivered and dropped frames, throughput, frame age, backlog, stage times and CPU use per replay mode. |
| `FLINT_VERIFY`, `FLINT_DETECTIONS`, `FLINT_DETECTION` | Correctness checks, detection count and individual boxes in original image pixels |

The runner writes to stderr. Local and board runs save its output in
`run.log` inside the run directory. On the board, stdout carries the
result archive. Tools such as Vitis, XRT and GNU time keep their native
output. The disassembler, JSON reports and CSV files keep their data formats.

## Benchmark and profile

### Collect a PR comment

After `make build` and deployment, run the following on the Mac with
the board available. Leave `RUNS`, `WARMUP` and
`ASYNC` unset in `.env` so the suite can set them for each run.

```sh
make profile-suite && pbcopy < build/profile-comment.md
```

Review the Markdown printed in the terminal and paste it into a PR
comment. The command copies the report to the clipboard. It never posts
to GitHub. Full logs, images, and traces stay in the local run directories.

The suite checks board health and verifies the probe, then measures
50 batches each for the saved schedule, a comparison schedule, two CUs
when available and a repeat of the saved schedule. It checks decoded
results against the probe. An untiled build is compared with 64-row
tiles and a tiled build with untiled execution. Both use the same SRAM,
order, placement, pinning and join policy. Controls use all eligible pairs.
Counter firmware profiles each worker count and two other row limits on
one CU (64 and 32 for a default build).
Each counter profile has eight launches per active CU including cold and warmup.
Trace firmware uses two launches per CU to limit trace volume.

Check the `m_axi_gmem0` READ row in each XRT section. To estimate program
port bytes per frame, multiply the transfer count by the reported average
size in KB and by 1,000, then divide by the expected launches per active
CU shown in that section (eight for counters, two for trace). The average
size can be rounded. The top-transfer table can select a different port between runs.
Compare host latency separately from these port measurements.

Before timing each invocation, the board copies the active XCLBIN into the
run directory on the board, hashes that copy and gives the same file to XRT.
The suite checks the digest and firmware metadata in every probe, benchmark
and profile log against the initial health check. If any differ, the suite
stops. Repeat the full suite after selecting one firmware image.

The report labels modeled DDR traffic and includes selected XRT summary
rows. Missing counter labels are flagged for review. Local synthesis and
routing excerpts are included only when the XCLBIN checksum recorded by
`make hls-fetch` matches the installed firmware. The suite uses the
currently deployed image. To collect device counters, build it with
`VITIS_PROFILE=counters` as described below.

### Run a single benchmark or profile

```sh
make benchmark WARMUP=2 RUNS=30
make profile WARMUP=1 RUNS=10
```

The runner uploads the program once per process. One cold batch and
`WARMUP` additional batches precede the timed interval. The default batch
has one frame. On dual-CU firmware only, `make benchmark ASYNC=1` submits
two independent CU launches before waiting. It requires at least two measured
frames and also works with `make profile ASYNC=1`. `RUNS` counts total
measured frames. An odd count ends with one frame. All frames use the same
image and the runner checks each result against the first.

`FLINT_BENCHMARK` reports aggregate FPS and median and p95 **batch**
latencies. Timing covers writes, synchronization, launch, completion and
head readback. It excludes program setup, logging, result comparison, SSH and Mac
preprocessing and decoding. For XRT counter totals include cold and warmup
frames, giving `(1 + WARMUP) * inflight + RUNS` launches.

Run `make build` once to refresh the Arm runner after updating the log format.
No firmware change is required. To compare runs, extract the summary from
each saved log with `grep -H '^FLINT_BENCHMARK ' build/run.*/run.log`.
The fields are `runs`, `warmup`, `inflight`, `batches`, `total_ms`, `fps`,
`batch_p50_ms` and `batch_p95_ms`. Throughput is `1000 * runs / total_ms`.

`make profile` records native XRT calls and GNU time output. For device
counters build with `make hls-build VITIS_PROFILE=counters` then fetch and
deploy the image. For a short device trace use `VITIS_PROFILE=trace` and
`make profile WARMUP=0 RUNS=1`. The small trace FIFO can overflow on a
long run. Inspect `profile/` inside the result directory. Use an
uninstrumented image for throughput measurements.

`make clean` removes build outputs including the isolated `arm-check`
sysroot. It preserves the deployment sysroot, its package cache and the
Python environment.
