# INT8 MAC array

The [MAC core](../hw/hls/MacCore.h) uses one multiply-accumulate loop for
every INT8 convolution in YOLOv5n. The default array targets 16 output channels
× 4 adjacent pixels × 4 reduction lanes, or 256 MACs per iteration. Four requantizers
convert the final sums and bias to four INT8 codes. Each lane optionally
applies its own copy of a 256-byte SiLU table before packing the word.

## Parallelism within one frame

One command processor feeds all output lanes from the same input window.
Each lane multiplies four reduction operands for each of four pixels.
The two-CU option gives eight lanes to each of two independent frames.
It duplicates the command processor, vector operations, memory interfaces,
scratchpad, line buffers and writeback logic. A single image uses only
the first CU on that build.

| Firmware | MACs per issue per CU | Total scratchpad | Total weight, line and sum buffers | Total FIFOs |
| --- | ---: | ---: | ---: | ---: |
| `MAC_CHANNELS=8` | 128 | 256 KiB | 176 KiB | 20 KiB |
| Default, one 16-channel CU | 256 | 256 KiB | 176 KiB | 24 KiB |
| `MAC_CHANNELS=32` | 512 | 256 KiB | 176 KiB | 32 KiB |
| `CUS=2`, two 8-channel CUs | 128 | 512 KiB | 352 KiB | 40 KiB |

These are logical capacities at 256 KiB of scratchpad per CU. Each CU also
uses 16 KiB of output staging RAM. The table excludes staging memories,
tables and physical packing. The 32-channel
experiment needs twice as many weight banks and drives more multipliers
from the same window. Check timing and fit before comparing throughput.

## What overlaps

After loading a block of weights and biases, `pipelineBatch` overlaps four
[HLS dataflow processes](https://docs.amd.com/r/2022.1-English/ug1399-vitis-hls/Dataflow-Viewer).

| Process | Work | Output buffering |
| --- | --- | --- |
| `loadInputs` | Read CHW activation words from DDR or SRAM | 2,048 words of four pixels |
| `formWindows` | Transpose pointwise stripes or gather spatial windows from rolling rows | 512 windows of 16 bytes |
| `macStripes` | Reuse each window across output groups and accumulate all taps and input channels | 32 packets per eight lanes, enough for two full 16-word groups |
| `requantize` | Apply bias, scaling and optional SiLU, then pack CHW words directly into staging RAM | 4,096 words of BRAM |

Bounded FIFOs let the producer work ahead while the consumer drains the
previous group. The MAC loop runs once per stripe across all reductions.
A short stripe with fewer than four issue slots per reduction inserts
idle slots to keep the [accumulator feedback distance](https://docs.amd.com/r/2022.1-English/ug1399-vitis-hls/pragma-HLS-dependence)
at least four. These slots consume no stream data. None occur on the three
YOLOv5n schedules below.

The pipeline reads the DDR arena and SRAM while the requantizer writes
to staging RAM. Keeping output writes outside the dataflow region lets
all four processes finish independently of AXI write responses.

Each batch covers part or all of one output row. For 1×1 layers the row
spans the flattened plane. The 16 KiB staging buffer gives each channel
256, 128, 64, 32 or 16 words for blocks of up to 16, 32, 64, 128 or 256
filters respectively. `commitLocal` copies each batch directly to SRAM.
For DDR, complete rows accumulate while another row fits. `commitDDR`
writes only the valid words per channel, using the full output plane
pitch for the destination. The spatial [ring buffer persists between batches](https://docs.amd.com/r/2024.2-English/ug1399-vitis-hls/Statics)
so later batches on the same row consume no new input words. The
[command checks](../hw/hls/Npu.h) reject overlapping tensors.

For a 1×1 DDR input, `loadInputs` reads up to 64 contiguous words per
channel (32 above 128 channels, 16 above 256). The first stripe streams
directly to the MAC. `PointReplay` reads the rest in MAC order from the
four idle line banks. SRAM inputs keep streaming one stripe at a time.

For 3×3 DDR inputs, each half of the line store can hold three rows when
`3 × (C/4) × ceil(W/8) ≤ 512` entries fit per bank. Each channel then
reads three consecutive rows, alternating halves so the two previous
rows remain available. The untiled spatial read loops fall from 35,200
to 13,200. Wider tensors, SRAM inputs and the stem still load one row at
a time. The counts below model the current source.

## Pointwise reads and pipeline cost

The untiled program reads 2,406,400 pointwise DDR words in 56,608
contiguous loops, down from 203,968 loops in
[`ad7bc8d`](https://github.com/YutongZhuu/FLINT/pull/18#issuecomment-7984382022).
On the [200 MHz KV260](npu-hardware.md#verified-kv260-configuration), untiled
throughput rose from 4.299 to 5.399 FPS (+25.6%) with the same width,
clock and SRAM budget. Across eight 64-row launches,
[XRT counters](https://github.com/YutongZhuu/FLINT/pull/31#issuecomment-7986557269)
recorded 1,082,912 `gmem1` reads, down from 2,144,928. Mean transfer size
doubled from 0.054 to 0.108 KB. These counts cover the whole port.

Run `make mac-profile` to reproduce the [stage work model](../scripts/npu/pipeline.py).
`build/mac-layers.csv` groups tiles by convolution. Sort by `floor` for
ideal cycles per layer, including writeback.
For each stripe, the MAC waits for fresh spatial rows or the fourth
pointwise channel. It emits results during the last reduction. The drain
receives and converts each result group in order. Writeback takes one
cycle per word. For the untiled frame the kernel reads 4,761,600 activation
words, produces 3,027,200 windows and stages 3,492,300 output words across
2,014 batches. At 200 MHz the model allows 14.13 ms for 2,826,700 DDR words
and 3.33 ms for 665,600 SRAM words. The DDR writes use 58,892 contiguous
loops (`write_runs`), down from 109,180. The AXI port can split a loop
at a 4 KiB boundary or after 64 words.

| Channels | Useful lanes during issue | MAC alone at 200 MHz | Ideal convolution pipeline at 200 MHz |
| ---: | ---: | ---: | ---: |
| 8 | 99.968% | 87.30 ms | 123.55 ms |
| 16 | 99.968% | 43.65 ms | 83.86 ms |
| 32 | 89.238% | 24.45 ms | 69.45 ms |

These optimistic counts assume II=1, zero arithmetic latency and unbounded
FIFOs. They omit weight setup, burst gaps, stalls, vector commands and
host work. Lane fill measures useful arithmetic during active iterations.
Only [RTL and board profiling](npu-hardware.md#profile-the-pipeline)
can show how often those iterations issue. The gap at 32 channels makes
the input and output rates important even with ideal overlap.

The same command times ONNX Runtime's CPU provider on the local machine,
from the quantized INT8 image to the three raw heads. It verifies the
heads and reports 50 warm runs at one thread and at the default thread
count. Run it on the target CPU for a relevant baseline. Compare against
measured FPGA frame latency including transfers for the same boundary.

## Data reuse

The command processor supplies packed CHW activations and OIHW weights. The kernel
prepares these four reduction operands on chip for each pixel.

| Layer | Four lanes per reduction step | Activation reuse |
| --- | --- | --- |
| 1×1 | Four input channels | Flatten the plane into stripes of 16, 32 or 64 pixels |
| 3×3 | Four input channels at one of nine offsets | Keep three or six rows per channel across stripes and output rows |
| 6×6 | One 2×2 subwindow of one input channel | Keep three pairs of rows and visit nine subwindows |

Each CU has 128 KiB of weights. The 8- and 16-channel arrays use eight
banks of 4,096 words. The 32-channel array uses 16 banks of 2,048 words.
Each wide array reads two filters per bank through the two URAM ports.
The aligned loader still stages eight filters at a time and pads empty
lanes locally without issuing another read.

The 32 KiB spatial line store supplies the same four words at every width.
Each output channel lane has four banks of partial sums. Doubling the
channel lanes halves each bank's depth, keeping the total at 16 KiB. Check the
[storage bindings](https://docs.amd.com/r/2022.1-English/ug1399-vitis-hls/set_directive_bind_storage)
and physical usage in the synthesis and route reports. A block covers 256,
128 or 64 output channels for reductions up to 128, 256 or 288 packed words
respectively. Each block needs one input pass. The largest 3×3 layers still
need multiple passes. The [shared shape checks](../hw/hls/Npu.h) cap the line buffer and
guard packed accesses. The compiler rejects unsupported operators. The
runner and hardware reject unsupported shapes before the MAC executes.

The [memory planner](simulator.md#lowering-and-scheduling) assigns
activation offsets and can keep convolution parameters in a reserved
suffix of each unit's SRAM.

## Memory requests per 640×640 frame for convolution alone

`make test` runs each of the 60 convolutions separately as a single-command
DDR program on its original ONNX Runtime input. The table counts requested
activation, weight, bias and parameter bytes, including 20 bytes of
metadata per convolution. The layer test omits activation tables, command
fetches, host synchronization and the effects of tiling and residency.

| Layer | Input bytes | Total bytes | MACs per byte |
| --- | ---: | ---: | ---: |
| 42 × 1×1 | 11,571,200 | 21,366,380 | 38.31 |
| 17 × 3×3 | 6,246,400 | 10,665,364 | 116.14 |
| 1 × 6×6 | 1,228,800 | 2,869,012 | 61.68 |

For complete graph traffic see the [hardware notes](npu-hardware.md#data-movement).
