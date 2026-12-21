# Dual INT8 MAC array

The [kernel](../hw/hls/MacInt8.cpp) uses one multiply-accumulate loop for
every INT8 convolution in YOLOv5n. Each iteration targets 8 output channels
× 4 adjacent pixels × 4 reduction lanes, or 128 MACs. Four requantizers
convert the final sums and bias to four INT8 codes. Each lane optionally
applies its own copy of a 256-byte SiLU table before packing the word.
The inner loop
targets an initiation interval of one cycle. Loading operands, preparing
windows, filling the pipeline and storing results also take cycles.

Vitis [links two compute units](https://docs.amd.com/r/2022.1-English/ug1393-vitis-application-acceleration/Creating-Multiple-Compute-Units)
from one compiled kernel. A serial graph uses `mac_i8_1`. With `ASYNC=1`,
workers 0 and 1 keep separate kernel handles and buffer pools for
`mac_i8_1` and `mac_i8_2`. Each worker runs an entire frame in graph order.
Both can request the same layer at once. The runtime keeps the slot lock
through readback and retains the existing timeout handling.

## Data reuse

The host still supplies packed NCHW activations and OIHW weights. The kernel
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
need multiple passes. The [shared shape checks](../hw/hls/MacInt8.h) cap
the line buffer and guard packed accesses. Unsupported shapes, groups,
dilations and incompatible bias scales fall back to the CPU.

The [activation residency plan](residency.md) adds a separate persistent
256 KiB SRAM per CU and determines which transfers are required.

## Memory requests per 640×640 frame for convolution alone

`make test-yolo` compares each native layer with ONNX Runtime and counts
32-bit words at the four kernel ports. One MAC is one multiply-accumulate.
The table compares the 59 convolutions offloaded by default at `75cc45d`
with the same layers here. Baseline counts include each aligned 16-byte
3×3 input read. Total bytes include inputs, weights, bias and output.
MB is decimal.

| Layers | Input MB before → now | Total MB before → now | MAC/byte before → now |
| --- | ---: | ---: | ---: |
| 42 × 1×1 | 26.624 → 11.571 | 36.418 → 21.366 | 22.47 → 38.31 |
| 17 × 3×3 | 13.374 → 6.246 | 17.793 → 10.665 | 69.61 → 116.14 |
| Combined | 39.998 → 17.818 | 54.211 → 32.031 | 37.95 → 64.22 |

The 6×6 stem adds 1.229 MB of input and 2.869 MB total. The 60-layer
target is 34,899,556 requested bytes per frame with SiLU and residency
disabled. See [activation residency](residency.md) for the full graph.
This count excludes
host copies, CPU layers and synchronization. Actual AXI burst lengths,
bus widths and DDR contention require hardware measurements. In particular,
the new input interface uses 32-bit words throughout, and small pointwise
stripes can produce short bursts.

## Hardware validation

Use the [KV260 setup and build instructions](workflow.md#build-and-run)
with this branch for **both** firmware and runtime. Start with the default
image and save the build log and `build/reports/`. Check `mac_i8_csynth.rpt`
and any child reports under `mac_i8/` for the achieved `MacLoop` interval,
inferred AXI widths and burst warnings. Check both instances in hierarchical
utilization, DSP and memory usage, clock frequency and routed slack.

After deployment, run the following from the Mac on the same input.

```sh
make health probe run
make benchmark ASYNC=0 WARMUP=2 RUNS=30
make benchmark ASYNC=1 WARMUP=2 RUNS=30
```

- Compare the two benchmark directories' `output.bin` files with `cmp`.
  [Check the model output against ONNX Runtime](build.md#compare-with-onnx-runtime).
- Expect 42 pointwise, 17 spatial and one stem device completion per frame,
  with zero host fallbacks and `device_silu=49` in `YOLO_IO`.
  Check that both worker IDs appear in async runs.
  Compare wall-clock FPS, median and p95 latency with the same runs on the
  baseline. Record whether the baseline ran the stem on the CPU.
- For a separate profiling run, build with `VITIS_PROFILE=counters`, deploy
  the matching image and repeat health and probe. Run
  `make profile ASYNC=1 WARMUP=2 RUNS=10`. Inspect both units' activity,
  stalls and per-port transfers. Divide aggregate traffic by all 13 frames
  including cold and warmup. Keep the unprofiled runs for timing comparisons.
