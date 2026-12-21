# Activation residency

The [planner](../scripts/yolo/plan_mac.py) runs before the pinned ONNX-MLIR
compiler. It replaces each supported static QDQ convolution with one
`ai.flint::flint_conv_i8` node, preserving the INT8 result shape and the
original quantization operands. The existing custom-op lowering emits one
`krnl.call` with an extra INT32 [plan](../driver/mac_plan.h) initializer.
Model files in `models/` stay unchanged. The planner targets this static
YOLO graph and rejects incompatible convolution signatures.

## SiLU on the FPGA

The planner finds `x * sigmoid(x)` by following graph values. It preserves
the original convolution rounding, then evaluates dequantization, SiLU and
the next quantizer on all 256 signed codes with ONNX Runtime. The INT8
table travels in the plan. XRT appends it to the bias buffer once per CU.
The kernel loads 64 words per activated launch and replicates them across
the four output lanes. Each lane indexes by the rounded code plus 128.
The same table runs in the CPU fallback and in diagnostic mode.

33 SiLUs have an immediate quantizer. Another 16 can use a downstream
quantizer because channel concatenation and nearest-neighbor resize only
select values, and scalar quantization with positive scale preserves
ordering for max pooling. These operators can run on INT8 data. Seven
SiLUs feed floating-point residual additions and one feeds two different
calibrations. Those eight keep their original floating-point operations.
The detection head's three standalone sigmoids also stay on the CPU.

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

Four batch-one channel concatenations have two equal, exclusive INT8
inputs and only MAC readers. Their producers write directly into opposite
halves of one DDR buffer using a word offset. Both halves must be ready
before a consumer runs. The `flint_join_i8` call keeps both dependencies
in the graph. It copies the halves on CPU runs, with residency disabled
or with incompatible XRT groups. Otherwise it requires no copy or launch.

## Verification

Run `make test test-yolo`. The native XRT fixture runs the staged C/C++
dispatcher and kernel with distinct host and device buffers. It checks
layer outputs against ONNX Runtime, cold and warm traffic, three different
inputs, a three-convolution chain, CPU taps, channel joins, separated memory
groups and injected failures. The failure cases deliberately print XRT error messages.
The fixture does not run the compiler or simulate FPGA timing.

Run `make test-fusion` with the pinned compiler before following the
[board workflow](workflow.md#build-and-run). Rebuild runtime and firmware
together for `mac-v3`. Confirm both CUs pass the SRAM, activation and offset
probe. Check inferred URAM, LUTRAM, the `StoreWords` interval and routed
slack. Compare the two benchmark output files with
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
| Original MAC, CPU SiLU | 18.125 | 1.884 | 13.969 | 33.978 |
| Warm residency, CPU SiLU | 14.438 | 0 | 13.969 | 28.408 |
| FPGA SiLU, `RESIDENCY=0` | 18.125 | 1.897 | 13.969 | 33.991 |
| FPGA SiLU, warm, incompatible groups | 12.032 | 0 | 11.563 | 23.595 |
| FPGA SiLU, warm, compatible groups | 4.915 | 0 | 5.828 | 10.744 |

With compatible groups, 19 results stay in SRAM and 16 stay in device DDR,
including eight channel slices. Of the 5,828,400 bytes downloaded per frame,
2,142,000 feed detection, 1,228,800 feed the eight floating-point SiLUs and
2,457,600 feed CPU operations after FPGA SiLU. The kernel requests 15,513,600
input bytes and writes 11,562,800 output bytes through external ports.
Device DDR forwarding removes host copies while retaining these port accesses.
