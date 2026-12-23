# FLNT v1 on the KV260

The `flint_npu` kernel runs a complete [FLNT v1 program](simulator.md#binary-format-v1)
in one launch per frame. The compiler owns placement and lifetimes. Each
compute unit (CU) executes its stream in order and has its own activation
arena in DDR and its own on-chip SRAM. Two CUs can run independent frames
from the same immutable program buffer.

The [one-CU build at 200 MHz](https://github.com/YutongZhuu/FLINT/pull/17#issuecomment-7971025526)
passed the dense probe. The new Arm detector has native coverage.

## Run without Xilinx tools

```sh
make test
make test SWEEP=1
```

The second command adds 120 schedules spanning five SRAM budgets up to
512 KiB, six tile heights, two execution orders and two placement policies.
Each run checks the three raw heads against the ONNX-verified reference
and compares instrumented C++ activation reads, writes and constant reads
with the simulator. The native runner uses two separately compiled
instances and a mock XRT runtime with separate host and device storage.
This checks buffer synchronization and independent state. The mock runs
synchronously and cannot predict hardware throughput.

## Build and check on the KV260

Follow the [workflow](workflow.md#one-time-setup) to set up and run
the board. Start the build, compile the program and runner on the Mac,
then retrieve the reports.

```sh
make hls-build build hls-logs hls-fetch
```

Start with `build/reports/summary.txt`. The build records estimated clock
period, loop initiation intervals and latency when Vitis supplies XML,
the `MacLoop` table row, and counts of relevant compiler warning lines.
These counts can overlap. Inspect `compile.log` and the HLS reports for
the causes of port conflicts, missed AXI bursts or an initiation interval
above one. An unknown loop latency can result from a variable trip count.

| File under `build/reports/` | What to inspect |
| --- | --- |
| `flint_npu_csynth.rpt`, `csynth.rpt` when emitted | Top-level [HLS estimates and resource bindings](https://docs.amd.com/r/2022.1-English/ug1399-vitis-hls/Synthesis-Summary) |
| `flint_npu/` | Function reports, loop details, storage mappings and available HLS logs |
| `timing_summary.rpt`, `clocks.rpt` | Routed setup and hold slack and clock constraints |
| `utilization.rpt`, `utilization_hierarchical.rpt`, `power.rpt` | Routed resource use, hierarchy and estimated power |
| `compile.log`, `link.log`, `route.log` | Full output from each completed tool invocation |

The default requests two CUs, each
with 256 KiB of shared activation and constant storage, in addition to the
MAC's weight, line and accumulator buffers. If routing is tight, try
`make hls-build CUS=1`. A larger single-CU experiment uses
`SRAM_KIB=512 CUS=1`. Each new build replaces the previous remote job.
For a timing failure with a compiled kernel, [retry implementation](workflow.md#retry-timing-closure)
with `make hls-relink` before changing the kernel clock or CU count.

**Deployment interrupts anyone using the FPGA.** Once the build is ready,
install the image and test both the baseline and the pinned schedule.

```sh
make hls-deploy health probe run
make probe SIM_ARGS='--order chain --pin 16'
```

The [runner](../driver/npu_runner.cpp) submits one frame to each named CU
before waiting. The probe uses the image and its intensity inverse,
swaps frames on the second round and checks that both CUs agree. A single
CU runs both images in sequence. On the pinned schedule, expect 16,060
bytes loaded per CU on the first frame and zero on the second. The Mac
checks both sets of raw heads against the simulator and compares decoded
predictions against the original model. See [build outputs](build.md).

Firmware metadata records the profile, `npu-v1`, SRAM KiB and CU count.
Both the health check and the board script verify this marker.

## Data movement

One program upload includes the command stream and all model constants.
For the default graph the file occupies 1,918,844 bytes and the buffer
occupies 1,918,848 bytes after padding. Each subsequent frame uses the
following XRT buffer ranges, even on a cold SRAM fill.

| Direction | Payload | Bytes |
| --- | --- | ---: |
| Host to device | Quantized input | 1,228,800 |
| Device to host | Three raw INT8 detection heads | 2,142,000 |
| Device to host | Completion record | 16 |

The host synchronizes 3,370,816 bytes per frame including status.
The detector reads mapped output buffers after synchronization. Probe and
benchmark runs copy all three heads into host memory. The default
200 commands include 118 tiled or whole convolution calls for 60 logical
layers. The native kernel requested 14,673,920 activation bytes from DDR,
wrote 10,692,400 and read 2,208,548 constant bytes. Adding 12,800 command
bytes gives the simulator's 27,587,668 logical bytes per frame. This total
excludes 96 bytes of header and I/O descriptors and 16 bytes of status.
Physical AXI traffic depends on burst packing and the memory controller.

- [ProgramBlock.h](../hw/hls/ProgramBlock.h) reads consecutive 256-bit
  beats covering each program range and selects 32-bit words locally.
  Weights for up to eight output channels are staged together before bank
  assignment and spatial packing. Adjacent ranges can share a boundary
  beat. The native test counts all such reads, including repeated beats.
  Pinned records use SRAM after their initial fill.
- [MacCore.h](../hw/hls/MacCore.h) implements the blocking MAC
  array, spatial window generator, bias, requantization and optional SiLU.
  It can read inputs and parameters from SRAM and drain to SRAM or DDR.
- [NpuVectors.h](../hw/hls/NpuVectors.h) handles pitched transfers, channel
  copies, four-lane table lookups and residuals, separable 5×5 max pooling
  and nearest-neighbor 2× resize. Separate read and write phases share
  a single SRAM port. Unpinned parameters come from the program in DDR.
- [Npu.cpp](../hw/hls/Npu.cpp) fetches commands and executes them in order.
  A reserved suffix of SRAM holds the packed constant prefix across frames.
  All other SRAM words belong to the current activation schedule.

## Launch contract and diagnostics

The three AXI masters take a read-only program (`gmem0`), read/write
arena (`gmem1`) and four-word status buffer (`gmem2`). The remaining
arguments are the program and arena byte lengths as unsigned 32-bit
values and a 64-bit tag. Allocate a 32-byte-aligned program buffer rounded
up to a whole 32-byte beat and zero the trailing bytes. Pass the exact
unpadded file length as `program_bytes` so padding cannot satisfy a
descriptor or parameter check. The arena and status ports are unchanged.

A nonzero low 63-bit tag identifies immutable program bytes. Bit 63
forces a cold fill even if that tag is already present. Start each new
session with this bit set. Reuse the low bits only for the same program.
Tag zero always reloads. A successful dispatch publishes the tag after
the final command. An execution error invalidates it. A rejected header
or I/O table leaves SRAM untouched. Discard results after any error.

The [shared checks](../hw/hls/Npu.h) bound regions, pitches, command
geometry and parameter offsets. The device checks record contents as it
executes. The host additionally tracks every initialized word to reject
reads before writes and incomplete outputs. This is a trusted compiler
interface. Other launchers must also check dataflow before submission.
The current executor supports up to 16 outputs, word-aligned planes,
the existing MAC shape limits, and widths divisible by four up to 1024
for pooling and resize. The runner caps each FLNT or INT8 file and the DDR
arena at 256 MiB.

| Status word | Meaning |
| --- | --- |
| 0 | 0 success, 1 header or capacity, 2 I/O, 3 opcode, 4 geometry, 5 address, 6 parameters, 7 overlap |
| 1 | Number of completed commands on success, failing command index on error, or `0xffffffff` before dispatch |
| 2 | Constant bytes loaded into SRAM this launch |
| 3 | Physical SRAM capacity in bytes |

Match a failing command index to `commands.txt`. The runner also checks
that the reported capacity agrees with the deployed firmware metadata.
