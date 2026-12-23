# FLINT accelerator compiler

`build/flint-compile` is a standalone C++17 executable. It imports a
quantized ONNX model, runs MLIR passes, then assembles the physical
instructions into a [FLNT v1 program](simulator.md#binary-format-v1).
The NPU reads that program once per frame. Changing the schedule does
not require an FPGA rebuild.

## Build on Apple Silicon

Install the Xcode Command Line Tools. From the repository root run

```sh
make compiler-deps
make -j4 compiler
build/flint-compile models/yolov5n-int8.onnx --out build/example --emit-mlir
```

[Setup](../compiler/setup.sh) installs LLVM, MLIR and LLD 20.1.8 and libonnx
1.24.0 from conda-forge into `toolchains/mlir`. It extracts the official
ONNX Runtime 1.19.2 release into `toolchains/onnxruntime`. Both directories
are local to this checkout and survive `make clean`. The first setup needs
network access. The compiler itself runs offline without Python.

For a preinstalled toolchain, set `MLIR_PREFIX` to the shared LLVM, MLIR,
libonnx, Protobuf and Abseil prefix, and `ORT_PREFIX` to the ONNX Runtime
C++ release with `include/onnxruntime_cxx_api.h` and `lib/`. The build
uses `mlir-tblgen` and `llvm-config` from `MLIR_PREFIX/bin`. The automated
setup and binary compatibility tests were validated on Apple Silicon.
Use matching official ONNX Runtime builds for the compiler and Python
reference. Even builds of the same version can round a SiLU value
differently at a quantization boundary.

## Follow a convolution through the compiler

1. [Import](../compiler/Import.cpp) checks the input graph, moves scalar
   quantization through value selection, and recognizes static QDQ
   convolutions. It uses ONNX Runtime to evaluate the actual activation
   functions on every possible input code. The supported model has a
   batch-one INT8 image and three terminal INT8 convolutions. The input
   quantizer and detection decoder stay in the original model.
2. The [logical dialect](../compiler/Flint.td) represents activations as
   SSA values of type `tensor<CxHxWxi8>`. A `flint.conv_i8` carries weights,
   bias, stride, padding, zero points and a requantization multiplier.
   [Verification and fusion](../compiler/Dialects.cpp) check shape and MAC
   limits and fold a single-use SiLU into its convolution. Shared results
   keep separate lookup operations.
3. [Lowering](../compiler/Lower.cpp) schedules the graph and assigns memory
   using SSA uses. It resolves joins, selects row tiles and emits one
   `flint_isa` operation per instruction. A pair of convolutions may become
   repeated `load`, `conv`, `conv`, `store` sequences. [Parameter packing](../compiler/Parameters.cpp)
   encodes residuals and optionally relocates hot weights into the
   resident prefix. See [scheduling options](simulator.md#lowering-and-scheduling).
4. The physical module starts with `flint_isa.program`, which holds the
   memory sizes, I/O descriptors and constants. The [assembler](../compiler/Emit.cpp)
   reads only this module, checks the commands using the [hardware
   definitions](../hw/hls/Npu.h), and writes little-endian 64-byte records.

## Inspect or replay a compiler stage

The first example writes `program.flint`, `flint.mlir` and `flint_isa.mlir`.
The native tool prints JSON metadata to standard output. Both textual
modules are self-contained. To change a schedule, compile the logical
module again. To reproduce the exact binary, assemble the physical one.

```sh
build/flint-compile build/example/flint.mlir --kib 512 --order chain --rows 32 --out build/alternate
build/flint-compile build/example/flint_isa.mlir --out build/reassembled
cmp build/example/program.flint build/reassembled/program.flint
```

Use `--import-only` to write `graph.mlirbc` for repeated scheduling. The
[Python adapter](../scripts/npu/compiler.py) uses this bytecode for sweeps.
The host CLI adds disassembly, traffic reports, host ONNX export, and
[simulation](simulator.md). It uses the compiled bytes directly.

```sh
make simulate SIM_ARGS='--emit-mlir'
make sim-sweep
make test SWEEP=1
```
