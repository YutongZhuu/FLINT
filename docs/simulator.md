# FLINT instruction set and simulator

The compiler lowers the calibrated YOLOv5n graph to one
serial command stream per image. The interpreter takes an INT8 image and
the program, then returns three packed INT8 detection heads. Only the host
quantizer and the detection decoder run outside that stream. The
[FPGA command processor](npu-hardware.md) consumes the same program.

## Run locally

After [compiler setup](compiler.md), run these commands from the repository root

```sh
make simulate
make test
make sim-sweep
make simulate SIM_ARGS='--kib 512 --rows 32 --order chain --policy reuse --out build/npu/512'
make sim-sweep SIM_ARGS='--sizes 256 512 --pins 0 4 8 16 32 48 64 128 256 --out build/npu/weights'
```

`make simulate` writes into `build/npu/`. It checks the three INT8 heads of
the original model and compares every decoded float with ONNX Runtime.
The decoder receives only the simulator's heads. `make test` also
builds the native kernel and checks each tiled convolution and its
logical memory requests. No board is required.

| File | Contents |
| --- | --- |
| `program.flint` | All instructions, constants and memory requirements |
| `commands.txt` | Disassembly with originating graph values |
| `plan.json` | Schedule, allocations, inclusive layer lifetimes, channel slices, tiled pairs and totals |
| `traffic.csv` | Per-command MACs, byte counts and estimated activation read requests |
| `image.i8`, `head0.i8` to `head2.i8`, `output.bin` | Quantized input, simulated outputs and host-decoded FP32 detections |
| `sweep.csv` | One row per schedule from `make sim-sweep` |

Replay the saved file independently of the compiler or model. The interpreter
requires only Python and NumPy.

```sh
.venv/bin/python -m scripts.npu disasm build/npu/program.flint
.venv/bin/python -m scripts.npu run build/npu/program.flint build/npu/image.i8
cmp build/npu/head0.i8 build/npu/replay/head0.i8
```

The default sweep scores 192 combinations without executing the arithmetic.
Add `SIM_ARGS='--verify samples/bus.jpg'` to `make sim-sweep` to replay
every schedule and check both the raw heads and the decoded output.
`--verify` also accepts a matching FP32 NCHW `.bin` file.

## What changes the memory traffic?

Each default 640×640 frame uploads 1,228,800 image bytes and downloads 2,142,000 bytes
across the three heads. The modeled **3,370,800 host bytes** exclude the
one-time program upload. The runner also reads 16 bytes of status per frame.

The table reports the lowest **logical DDR traffic** in decimal MB per frame
for the supplied INT8 model. Each worker has its own SRAM budget.
The existing MAC weight, line and accumulator buffers are separate.

| SRAM (KiB) | Whole tensors | With tiling allowed | Order | Placement | Row cap |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | 40.558 | 40.558 | graph | first | 0 |
| 64 | 40.148 | 35.481 | chain | reuse | 16 |
| 128 | 37.588 | 31.368 | graph | first | 32 |
| 256 | 32.264 | 26.615 | chain | first | 64 |
| 512 | 24.635 | 19.381 | chain | first | 32 |
| 1,024 | 15.931 | 12.918 | chain | first | 16 |
| 2,048 | 7.739 | 5.319 | chain | reuse | 64 |
| 4,096 | 5.281 | 5.281 | graph | first | 0 |

At 256 KiB, `--order chain --policy first` uses 76 commands untiled.
A 64-row cap cuts traffic by 17.5% but needs 200 commands and adds
9,175,040 halo MACs. With the same cap, `--policy reuse` keeps the three
max pools and a four-pass convolution input in SRAM. It moves 27.192 MB
in 166 commands, with 82,140 estimated reads versus 121,338. Compare
[board timings](npu-hardware.md#verified-kv260-configuration) only for
the same order, placement and tile settings.

The [traffic model](../scripts/npu/machine.py) counts activation reads
including output-channel passes, writes, constant fetches, tile halos
and 64 bytes per instruction. It counts a pinned record once on cold
start and charges subsequent reads to SRAM. `spill_read` and `spill_write`
are the intermediate activation portions of DDR reads and writes. The
totals exclude CPU processing, the program upload, padding to bus bursts,
controller latency and contention. They cannot predict clock rate, FPS,
or whether a configuration fits after routing.

`gmem1_reads` estimates DDR activation read requests per frame on the
16-channel kernel. It splits contiguous runs at 64 words and 4 KiB page
boundaries and accounts for the conditional single-word pool reads.
`make profile-suite` scales the estimate to the number of launches per CU
for comparison with XRT. It matches the three [measured schedules](https://github.com/YutongZhuu/FLINT/pull/31#issuecomment-7986557269)
with their original addresses. Moving buffers can change the count while
leaving logical bytes unchanged.

## Lowering and scheduling

The [MLIR compiler](compiler.md) imports standard ONNX into the logical
`flint` dialect. The backend lowers it to the physical `flint_isa` dialect
and assembles the command stream. For example, `flint.conv_i8` lowers to
one or more `flint_isa.conv` instructions. Run
`make simulate SIM_ARGS='--emit-mlir'` to inspect both modules.

1. [ONNX import](../compiler/Import.cpp) and [SiLU fusion](../compiler/Dialects.cpp)
   preserve the original convolution quantizer and 49 SiLU tables. Three
   maps cover one requantization and two calibrations of a shared SiLU.
   Seven residuals each fold in one more SiLU, preserving all 57 activations.
2. [Scheduling](../compiler/Lower.cpp) follows graph order or
   prioritizes a ready sole consumer (`--order chain`). At a fork, chain
   runs a pointwise map early so that its source can die before the
   branches rejoin. The planner places channel
   branches at consecutive offsets of a shared allocation spanning all
   uses of the slices. This eliminates 13 joins on this model. `--copy`
   emits explicit transfers to compare the cost.
3. `--policy first` allocates whole values by first use. `reuse` ranks
   values by estimated DDR read requests saved per SRAM byte per live
   layer. It counts input passes, up to 256 bytes per burst, row limits
   on spatial reads and single-word pool reads. Both policies try first
   fit over closed live intervals, then try placing longer-lived tensors
   at the upper edge to leave contiguous space below. The second layout
   must reduce estimated DDR reads without increasing activation bytes
   before tiling. When all 256 lookup entries preserve their input, the
   planner shares eligible DDR storage or emits a transfer.
4. `--rows N` caps the final output height of each tile. The default is
   zero because [untiled inference was faster on the KV260](npu-hardware.md#verified-kv260-configuration).
   For adjacent convolutions with a single-use DDR intermediate,
   the scheduler looks for scratch space free over both calls. It works
   backwards from each output strip through both kernels, clips the halo
   at image boundaries and adjusts top padding. Two scratch buffers
   suffice because the second convolution can overwrite the input strip
   after the first finishes. A transfer gathers or scatters consecutive
   rows of every channel. The scheduler accepts a pair only when external
   bytes decrease including extra commands and uncached constants.
   It then allocates DDR, skipping the intermediate and extending the
   source lifetime until the last tile drains. The input and outputs have
   disjoint addresses. Temporaries reuse the image after its last read and
   output space before its first write. Reload the image for every launch.
   The dense model fits in 3,370,800 bytes of DDR per arena, the combined
   size of its input and three heads.
5. `--pin N` withholds N KiB before activation placement and packs whole
   weight, bias and activation-table records by descending read frequency,
   breaking ties by size. Unfilled space in that reservation stays unused.
   Pinning follows tile selection. The search is heuristic and does not
   explore every possible placement or tile grouping.

### Compare tile pairs

`--tile-mask N` keeps a subset of the pairs in an unmasked `plan.json`.
Bit 0 selects the first pair. For example,
`make simulate SIM_ARGS='--rows 64 --tile-mask 5'` keeps pairs 1 and 3.
DDR placement runs again with those intermediates removed. Disabled pairs
cannot be replaced by overlapping candidates.

After `make build`, run `make tile-suite` on a free KV260. One SSH session
times all 16 masks at 256 KiB with row limits of 64 and 8, then repeats
in reverse order. Each trial uses CU 1 and verifies all raw heads against
the same ONNX-checked sample. `tiles.csv` records each trial’s p50/p95,
halo MACs, parameter bytes, `gmem1_reads` and mean tile DMA length in words.
Physical AXI bursts can be shorter.

The suite selects pairs that lower mean p50 at 64 rows and evaluates that
fixed mask at 8 rows. `gap_ms` compares it with the fastest measured mask.
`beats_controls=1` requires its slower repeat to beat both repeats of the
untiled and minimum-byte plans. The suite leaves compiler defaults unchanged.

## Binary format v1

The [assembler](../compiler/Emit.cpp) and [decoder](../scripts/npu/isa.py) use little-endian
32-bit words. Tensor addresses are byte offsets. Bit 31 selects SRAM when
set and DDR otherwise. Tensors are batch-one INT8 CHW with four-byte
alignment. Each instruction completes before the next begins. There are
no runtime allocation calls, pointers to host tensors or hidden callbacks.

| Section | Layout |
| --- | --- |
| Header, 32 bytes | ASCII `FLNT`, version 1, SRAM bytes, DDR arena bytes, output count, command count, constant bytes, pinned prefix bytes |
| I/O, 16 bytes each | Input then outputs in graph order, each with DDR address, C, H, W |
| Commands, 64 bytes each | Fixed 16-word records below |
| Constants | Packed, four-byte aligned. The pinned prefix occupies the upper end of SRAM across frames. |

| Word | Field |
| ---: | --- |
| 0 | Opcode |
| 1–2 | Source A and destination addresses |
| 3–5 | Source C, H, W |
| 6 | Source B for ADD, destination channel stride in bytes for STORE or COPY |
| 7–9 | CONV output channels, height, width |
| 10–13 | CONV square kernel size, stride, left and top padding |
| 14 | Byte offset from the start of constants |
| 15 | Source channel stride in bytes for LOAD or COPY |

Unused operands are zero. Zero channel stride means contiguous planes.
The input and output shape of each vector operation agree except for RESIZE.

| Opcode | Semantics |
| --- | --- |
| 1 LOAD, 2 STORE, 3 COPY | DDR to SRAM, SRAM to DDR, or within one space. Copy C planes of H × W bytes. |
| 4 CONV | 1×1, 3×3 or 6×6. Three signed INT32 zero points (image, weight, result), UINT32 SiLU flag, FP32 multiplier, OIHW INT8 weights, INT32 biases, optional 256-byte SiLU map. |
| 5 MAP | One signed byte for each input code in order −128 through 127. |
| 6 ADD | INT32 multiplier, UINT32 right shift, 256 INT32 biases. Compute `clamp_i8((a * multiplier + bias[b + 128]) >> shift)` with an arithmetic shift. |
| 7 MAXPOOL | 5×5, stride one, padding two with −128. |
| 8 RESIZE | Nearest-neighbor duplication by two on each spatial axis. |

### How ADD preserves calibrated residuals

At compile time ONNX Runtime evaluates all 65,536 code pairs for the
original dequantization, SiLU, addition and output quantizer. For each
candidate shift the compiler scales the linear skip input by the
input-to-output scale ratio. For every code of the other branch it
intersects the bias ranges that would give the required output for all
256 skip codes. Saturation at either endpoint removes one bound. The
compiler checks the INT32 accumulator range and every output code before
accepting the 1,032-byte descriptor. It rejects a calibration if it finds
no exact encoding.
