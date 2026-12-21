# Activation residency

The [planner](../scripts/yolo/plan_mac.py) runs before the pinned ONNX-MLIR
compiler. It replaces each supported static QDQ convolution with one
`ai.flint::flint_conv_i8` node, preserving the INT8 result shape and the
original quantization operands. The existing custom-op lowering emits one
`krnl.call` with an extra INT32 [plan](../driver/mac_plan.h) initializer.
Model files in `models/` stay unchanged. The planner targets this static
YOLO graph and rejects incompatible convolution signatures.

## Data placement

Each CU gets a persistent 256 KiB activation store alongside its existing
line and weight buffers. Input and output offsets count 32-bit words.
A negative one selects the external port. A stage flag copies a reused
external input to SRAM once, at its first consumer. The kernel can read and
write either space independently. No separate copy launches are needed.

The planner uses first fit over inclusive lifetimes from the first producer
or host upload through the last reader. It reserves space for device edges,
shared inputs and inputs scanned in multiple output blocks. Single-use
host tensors stream through the external ports. The runtime uses value IDs
and reader counts, checks for live overlaps, and retires the input after
its last use. The CU lock covers each synchronous launch and readback.
A new frame invalidates prior activation tags. Immutable filter and bias
buffers persist per layer and CU across frames.

A tensor that exceeds the available space can stay in a device DDR buffer.
Forwarding between incompatible XRT groups uses a host copy. CPU consumers
and graph outputs always get materialized data. The host memref of a
device-only result carries shape and dependencies, and its data is never
read on the CPU. A missing producer, unsafe overlap or failed planned launch
invalidates the frame. Benchmarks reject it and single-image inference
replays from the beginning on CPU. Calls outside a managed frame take the
fully materialized path.

## Verification

Run `make test test-yolo`. The native XRT fixture runs the staged C/C++
dispatcher and kernel with distinct host and device buffers. It checks
layer outputs against ONNX Runtime, cold and warm traffic, two different
inputs, a three-convolution chain, CPU taps, separated memory groups, and
injected failures. The failure cases deliberately print XRT error messages.
The fixture does not run the compiler or simulate FPGA timing.

Run `make test-fusion` with the pinned compiler before following the
[board workflow](workflow.md#build-and-run). Rebuild runtime and firmware
together. Confirm both CUs pass the persistent SRAM probe. Check inferred
URAM and routed slack, and compare the two benchmark output files with
`cmp` using the directories printed by these commands.

```sh
make benchmark RESIDENCY=0 ASYNC=1 WARMUP=2 RUNS=30
make benchmark ASYNC=1 WARMUP=2 RUNS=30
```

`YOLO_IO` counts bytes passed to host copy operations. The SRAM fields
count logical tensor sizes on local paths, including staged inputs. Use
device counters for physical bus traffic. A cold worker uploads its own
constants once. The table uses decimal MB for the supplied model.

| Native path | Input uploads | Constant uploads | Output downloads | Total |
| --- | ---: | ---: | ---: | ---: |
| Materialize every call | 18.125 | 1.884 | 13.969 | 33.978 |
| Warm residency | 14.438 | 0 | 13.969 | 28.408 |

The original graph has 50 unique convolution inputs for 60 calls, with no
direct device-only edges between convolutions. Staging reduces the kernel's
input reads from 19,046,400 to 17,305,600 bytes. This is separate from the
host copy counts above.
