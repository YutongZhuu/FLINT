# FLNT v1 on the KV260

The `flint_npu` kernel runs a complete [FLNT v1 program](simulator.md#binary-format-v1)
in one launch per frame. The compiler owns placement and lifetimes.
The default compute unit (CU) executes the stream in order with one
activation arena in DDR, one on-chip scratchpad and one [16-channel
MAC array](mac.md). A second CU is optional for independent frames.

## Verified KV260 configuration

The [Vitis 2024.2 build of `19d0c1f`](https://github.com/YutongZhuu/FLINT/pull/31#issuecomment-7986557269)
used one 16-channel CU, 256 KiB of SRAM, a 200 MHz kernel and XRT counters.
`LoadWords`, `PointLoop`, `PointReplay` and `MacLoop` achieved II=1. Routed
setup and hold slack were +0.011 ns and +0.010 ns. The design used
80,609 LUTs, 117,020 FFs, 83 BRAM36, 32 URAM and 360 DSPs. To reproduce
the [implementation settings](workflow.md#retry-timing-closure), run

```sh
make hls-build build hls-logs hls-fetch CUS=1 MAC_CHANNELS=16 SRAM_KIB=256 KV260_KERNEL_CLOCK_HZ=200000000 VITIS_PROFILE=counters VITIS_STRATEGY=Performance_ExplorePostRoutePhysOpt
```

The sample and its inverse matched all three raw heads and decoded outputs.
Host timings cover 50 frames after three warmups per schedule on the same
bitstream, including input synchronization and dense output readback.

| Schedule | Commands | FPS | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| 64 rows | 200 | 5.189 | 192.649 | 193.063 |
| Untiled | 76 | 5.399 | 185.183 | 185.484 |
| 64 rows, repeat | 200 | 5.165 | 192.696 | 195.418 |

Use host elapsed times for latency. The 32-channel configuration is
experimental. Its [earlier build missed setup timing](https://github.com/YutongZhuu/FLINT/pull/18#issuecomment-7979264387).

## Run without Xilinx tools

```sh
make test
make test SWEEP=1
```

The second command adds 120 schedules spanning five SRAM budgets up to
512 KiB, six tile heights, two execution orders and two placement policies.
Each run checks the three raw heads against the ONNX-verified reference
and compares instrumented C++ activation reads, writes and constant reads
with the simulator. The default native runner links one wide kernel.
Tests also replay 8-, 16- and 32-channel kernels and build a second
runner with two independent 8-channel kernels.
The mock XRT runtime keeps separate host and device storage to check
synchronization. It runs synchronously and cannot predict hardware throughput.

## Profile the pipeline

Run `make mac-profile` locally for [stage counts and the CPU baseline](mac.md#pointwise-reads-and-pipeline-cost).
The native stream substitute checks for missing or extra packets. Its
queues are unbounded because C simulation runs stages sequentially.

The [DDR-only RTL check](https://github.com/YutongZhuu/FLINT/pull/18#issuecomment-7980798618)
verified 6,435 output words in 23,507 cycles at 16 channels and 23,489
cycles at 32 channels with `COSIM_CASE=original`.

Start on the Vitis host with one 16-channel DDR convolution. No board or
place-and-route job is needed. Use the repository root with the Vitis
environment loaded.

```sh
make hls-cosim MAC_CHANNELS=16 COSIM_CASE=minimal
```

Each [co-simulation](../scripts/vitis/cosim.tcl) creates a project under
`build/` and prints its path. The [bench](../tests/npu/cosim.cpp) checks
the status and every output byte.

If the minimal case stalls, run `COSIM_CASE=copy` to check the control and
memory path without convolution. If the minimal case passes, run
`COSIM_CASE=diagnose`. Each name below also selects one transaction.

| RTL transaction | Case | What it exercises at 16 channels |
| ---: | --- | --- |
| 1 | `copy` | Four DDR bytes, no MAC pipeline |
| 2 | `minimal` | One 1×1 output group |
| 3 | `partial` | 33 filters, partial final group |
| 4 | `results` | 48 packets per 32-entry result FIFO, 528 output words |
| 5 | `codes` | Four stripes staged together, 64 words committed per DDR channel |
| 6 | `local` | Small 1×1 with SRAM load, commit and store |
| 7 | `stem-ddr` | Cropped 6×6 stem with 640-pixel input rows in DDR, two commits |
| 8 | `stem-sram` | Same stem in SRAM, second batch reuses the line buffer |
| 9 | `compact` | Empty first group, short replay, threshold ties and saturated classes |
| 10 | `original` | First transaction of the original test, three full DDR batches and a short tail |

Total traffic can exceed FIFO capacity as the consumer drains it. Check
actual occupancy and blocked reads or writes. Use the simulator's completed
RTL transactions and advancing simulation time. C test labels can appear
before RTL starts. Save the last kernel start/done transitions, outstanding
AXI reads and write responses, and any deadlock report.

`COSIM_TRACE=port` is the default. Set `COSIM_TRACE=all` for internal
handshakes in a small stalled case. The [trace options](https://docs.amd.com/r/2024.2-English/ug1399-vitis-hls/cosim_design)
also accept `none`. Multi-transaction runs enable
[Dataflow Viewer profiling](https://docs.amd.com/r/2024.2-English/ug1399-vitis-hls/Dataflow-Viewer).
Inspect `loadInputs` and `formWindows` when the MAC waits for input.
For blocked result writes, inspect `requantize` and the staging RAM.
Check that `pipelineBatch` returns before `commitDDR` or `commitLocal`
starts. For DDR, check write responses before the next batch begins.

`make hls-cosim` defaults to `COSIM_CASE=full`, four DDR and SRAM
transactions covering 1×1 and 3×3 convolutions.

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
The summary flags reported stage loops with an achieved II above one.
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

The default now puts all 16 output lanes on one frame. Check `FLINT_BUILD`
for `cus=1` and `mac_channels=16`, then check that `MacLoop` achieves II=1,
the weight banks support two reads per cycle and routed setup and hold
slack are nonnegative. Use the [200 MHz counter build](workflow.md#retry-timing-closure)
with `MAC_CHANNELS=8` and `MAC_CHANNELS=16` in separate builds. Include
`MAC_CHANNELS=32` if the wider array fits and closes timing. Compare
the [same schedules](mac.md#pointwise-reads-and-pipeline-cost) with `make profile-suite`.
Fetch each result before starting the next job, which replaces it.
For a timing failure with a compiled kernel, [retry implementation](workflow.md#retry-timing-closure)
with `make hls-relink` before changing the kernel clock or CU count.

**Deployment interrupts anyone using the FPGA.** Once the build is ready,
install the image and test both the baseline and the pinned schedule.

```sh
make hls-deploy health probe run
make probe SIM_ARGS='--order chain --pin 16'
```

The [runner](../driver/npu_runner.cpp) probes the image and its intensity
inverse in sequence. On dual-CU firmware it submits a frame to each CU
before waiting, swaps frames on the second round and checks that both
CUs agree. On the pinned schedule, expect 16,060
bytes loaded per CU on the first frame and zero on the second. The Mac
checks both sets of raw heads against the simulator and compares decoded
predictions against the original model. See [build outputs](build.md).

Firmware metadata records the profile, `npu-v1`, SRAM KiB and CU count.
Both the health check and the board script verify this marker.

## Data movement

One program upload includes the command stream and all model constants.
For the default graph the file occupies 1,910,652 bytes and the buffer
occupies 1,910,656 bytes after padding. Each subsequent frame uses the
following XRT buffer ranges, even on a cold SRAM fill.

| Direction | Payload | Bytes |
| --- | --- | ---: |
| Host to device | Quantized input | 1,228,800 |
| Device to host | Three raw INT8 detection heads | 2,142,000 |
| Device to host | Completion record | 16 |

The host synchronizes 3,370,816 bytes per frame including status.
For RGB runs the Arm writes INT8 pixels directly into the mapped input
before synchronization and reads the mapped heads after synchronization.
This saves a 1,228,800-byte host copy. Probe and benchmark runs still
copy input and all three heads for verification. The default
76 commands include 60 whole convolutions. The native kernel requested
17,561,600 activation bytes from DDR, wrote 13,764,400 and read 1,905,692
constant bytes. Adding 4,864 command bytes gives the simulator's
33,236,556 logical bytes per frame. This total
excludes 96 bytes of header and I/O descriptors and 16 bytes of status.
Physical AXI traffic depends on burst packing and the memory controller.

- [ProgramBlock.h](../hw/hls/ProgramBlock.h) reads consecutive 256-bit
  beats covering each program range and selects 32-bit words locally.
  Weights for up to eight output channels are staged together before bank
  assignment and spatial packing. Adjacent ranges can share a boundary
  beat. The native test counts all such reads, including repeated beats.
  Pinned records use SRAM after their initial fill.
- [MacCore.h](../hw/hls/MacCore.h) overlaps input loads, window
  generation, MACs and requantization with optional SiLU.
  SRAM inputs and parameters share a single port. Both output paths use
  the same 16 KiB BRAM buffer and a separate [write phase](mac.md#what-overlaps).
- [NpuVectors.h](../hw/hls/NpuVectors.h) handles pitched transfers, channel
  copies, four-lane table lookups and residuals, separable 5×5 max pooling
  and nearest-neighbor 2× resize. Separate read and write phases use
  the shared SRAM. Unpinned parameters come from the program in DDR.
- [Npu.cpp](../hw/hls/Npu.cpp) fetches commands and executes them in order.
  A reserved suffix of SRAM holds the packed constant prefix across frames.
  All other SRAM words belong to the current activation schedule.

## Compact RGB output

Try `make run-local COMPACT=1` or `make stream-local COMPACT=1`. Board
runs need matching firmware. The verified #31 image rejects this option.
Use the default FPGA heads. `--arm-heads` removes the layers that perform
compaction. Probe and benchmark return the original program outputs.

The runner changes only the uploaded copy of the three terminal 1×1
commands to `Detect` (opcode 9). All 60 convolutions stay on the FPGA.
The FPGA computes objectness for up to 64 pixels and skips a group if
no anchor can pass. For a surviving group it reuses the inputs in the
line buffer to compute the full projection and find the best classes.
The Arm synchronizes a four-byte count per head, then 12 bytes per
survivor. It applies the final score cutoff and suppression. At 640×640
even 25,200 survivors fit in 302,412 bytes of the existing head space.
`FLINT_COMPACT` reports output bytes per launch. KV260 latency is unmeasured.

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
