# INT8 MAC array

The [MAC core](../hw/hls/MacCore.h) uses one multiply-accumulate loop for
every INT8 convolution in YOLOv5n. Each iteration targets 8 output channels
× 4 adjacent pixels × 4 reduction lanes, or 128 MACs. Four requantizers
convert the final sums and bias to four INT8 codes. Each lane optionally
applies its own copy of a 256-byte SiLU table before packing the word.
The inner loop
targets an initiation interval of one cycle. Loading operands, preparing
windows, filling the pipeline and storing results also take cycles.

Each `flint_npu` instance contains one array. A serial run uses
`flint_npu_1`. With `ASYNC=1` the runner uses two kernel handles,
independent arenas and per-CU SRAM. The units share the read-only
program in DDR.

## Data reuse

The command processor supplies packed CHW activations and OIHW weights. The kernel
prepares these four reduction operands on chip for each pixel.

| Layer | Four lanes per reduction step | Activation reuse |
| --- | --- | --- |
| 1×1 | Four input channels | Flatten the plane into stripes of 16, 32 or 64 pixels |
| 3×3 | Four input channels at one of nine offsets | Keep three rows per channel across stripes and output rows |
| 6×6 | One 2×2 subwindow of one input channel | Keep three pairs of rows and visit nine subwindows |

Each instance requests 128 KiB of banked weight storage, 32 KiB for inputs
and 16 KiB for partial sums. These are logical capacities. Check the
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
Actual AXI burst lengths, bus widths and DDR contention require board
measurements. Short pointwise stripes can produce short bursts.
