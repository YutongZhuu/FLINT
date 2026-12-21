# FLINT

FLINT compiles YOLOv5n for a local CPU or a Kria KV260. On the board, the
[MyAccel runtime](third_party/onnx-mlir) uses XRT to offload supported
convolutions to the FPGA. Two instances of the [INT8 MAC array](docs/mac.md)
can each run all 60 YOLOv5n convolutions and 49 of 57 SiLU activations.
The [memory planner](docs/residency.md) keeps intermediate values on
the FPGA or in device DDR between calls. The Arm CPU runs the remaining ops.

The optional [NPU firmware](docs/npu-hardware.md) runs the compiled INT8
graph from image to detection heads in one FPGA launch per frame. It
shares the MAC datapath with the default build. The NPU path has native
C++ coverage and still needs synthesis and KV260 validation.

## Start here

Install Git, Make, Bash, patch and Clang with C++17 support. Run these commands
from the repository root.

```sh
git submodule update --init --recursive
make            # List commands
make test       # Check the runtime and kernels locally
make test-yolo  # Replay INT8 layers with ONNX Runtime and count memory requests
make simulate   # Compile an experimental NPU program and check the bus image
make sim-sweep  # Compare SRAM budgets, tile heights and scheduling policies
make test-sim   # Cross-check the simulator with the native MAC kernel
make test-npu   # Run the hardware source and board runner with mock XRT
```

The local tests run without an ONNX-MLIR build, Vitis or a board.

- [KV260 workflow](docs/workflow.md) covers setup, builds, deployment and board checks from the Mac.
- [Compiler and inference](docs/build.md) covers MyAccel, local inference and output comparisons.
- [Instruction set and simulator](docs/simulator.md) covers the software prototype,
  its binary format, and the memory tradeoffs measured on YOLOv5n.
- [NPU hardware](docs/npu-hardware.md) covers the command processor, transfer budget,
  firmware options and two-frame board check.

`make clean` removes local outputs and keeps the sysroot, package cache,
Python environment and compiler build.
