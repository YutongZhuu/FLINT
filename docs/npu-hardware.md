# FLNT v1 on the KV260

The experimental `flint_npu` kernel runs a complete [FLNT v1 program](simulator.md#binary-format-v1)
in one launch per frame. The compiler owns placement and lifetimes. Each
compute unit (CU) executes its stream in order and has its own activation
arena in DDR and its own on-chip SRAM. Two CUs can run independent frames
from the same immutable program buffer. The existing `mac-v3` firmware
remains the default for ONNX-MLIR.

**Validation status** — The HLS C++ source and runner have been exercised
natively. Synthesis, timing, resource fit, the real XRT build and board
execution still need verification.

## Run without Xilinx tools

```sh
make test test-yolo test-sim test-npu
make test-npu NPU_SWEEP=1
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

Use the SSH, Vitis, sysroot and XRT setup in the [workflow](workflow.md#one-time-setup).
The standalone runner uses the matching Arm XRT headers and library on
the Mac and the installed XRT library on the board. It skips ONNX-MLIR.
Run from the Mac repository root.

```sh
make hls-build NPU=1
make hls-logs
make hls-fetch
```

Inspect `build/reports/flint_npu_csynth.rpt`, the function reports in
`build/reports/flint_npu/`, routed timing and utilization. Check the
`MacLoop` initiation interval, AXI burst inference, URAM mapping and any
port conflicts in the vector loops. The default requests two CUs, each
with 256 KiB of shared activation and constant storage, in addition to the
MAC's weight, line and accumulator buffers. If routing is tight, try
`make hls-build NPU=1 NPU_CUS=1`. A larger single-CU experiment uses
`NPU_KIB=512 NPU_CUS=1`. Each new build replaces the previous remote job.

**Deployment interrupts anyone using the FPGA.** Once the build is ready,
install the image and test both the baseline and the pinned schedule.

```sh
make hls-deploy health
make npu-run
make npu-run SIM_ARGS='--order chain --pin 16'
# With the 512 KiB firmware
make npu-run SIM_ARGS='--kib 512 --rows 32 --order chain --policy reuse'
```

The Mac prepares the bus image and its intensity inverse, verifies both
against ONNX Runtime, and stages the runner, program and two images in a
temporary board directory. The [runner](../driver/npu_runner.cpp) submits
one frame to each named CU before waiting, swaps frames on the second
round and checks that the CUs agree. A single CU runs both images in
sequence. On the pinned schedule, expect 16,060 bytes loaded per CU on
the first frame and zero on the second. The Mac compares both returned
sets of heads byte for byte and saves the program, inputs, plan, traffic
report, expected heads and actual heads under `build/npu-board.*/`.
Submission-to-completion times exclude host transfers and SSH.

Firmware metadata records the profile, `npu-v1`, SRAM KiB and CU count.
`make npu-run` checks this marker. To return to the ONNX-MLIR workflow,
build and deploy the default image again with the [matching runtime](workflow.md#build-and-run).
`MIXED=1` applies only to the default image.

## Data movement

One program upload includes the command stream and all model constants.
For the default graph it occupies 1,918,844 bytes. Each subsequent frame
uses the following XRT buffer ranges, even on a cold SRAM fill.

| Direction | Payload | Bytes |
| --- | --- | ---: |
| Host to device | Quantized input | 1,228,800 |
| Device to host | Three raw INT8 detection heads | 2,142,000 |
| Device to host | Completion record | 16 |

The host requests 3,370,816 bytes per frame including status. The default
200 commands include 118 tiled or whole convolution calls for 60 logical
layers. The native kernel requested 14,673,920 activation bytes from DDR,
wrote 10,692,400 and read 2,208,548 constant bytes. Adding 12,800 command
bytes gives the simulator's 27,587,668 logical bytes per frame. This total
excludes 96 bytes of header and I/O descriptors and 16 bytes of status.
Physical AXI traffic depends on burst packing and the memory controller.

- [MacCore.h](../hw/hls/MacCore.h) implements the shared blocking MAC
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
values and a 64-bit tag. The host must supply true buffer lengths.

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
for pooling and resize. The runner caps each input file and the DDR
arena at 256 MiB.

| Status word | Meaning |
| --- | --- |
| 0 | 0 success, 1 header or capacity, 2 I/O, 3 opcode, 4 geometry, 5 address, 6 parameters, 7 overlap |
| 1 | Number of completed commands on success, failing command index on error, or `0xffffffff` before dispatch |
| 2 | Constant bytes loaded into SRAM this launch |
| 3 | Physical SRAM capacity in bytes |

Match a failing command index to `commands.txt`. The runner also checks
that the reported capacity agrees with the deployed firmware metadata.
