# FLINT

FLINT compiles YOLOv5n for a local CPU or a Kria KV260. On the board, the
[MyAccel runtime](third_party/onnx-mlir) uses XRT to offload supported
convolutions to the FPGA. Two instances of the [INT8 MAC array](docs/mac.md)
can each run all 60 YOLOv5n convolutions and 49 of 57 SiLU activations.
The [memory planner](docs/residency.md) keeps intermediate values on
the FPGA or in device DDR between calls. The Arm CPU runs the remaining ops.

## Start here

Install Git, Make, Bash, patch and Clang with C++17 support. Run these commands
from the repository root.

```sh
git submodule update --init --recursive
make            # List commands
make test       # Check the runtime and kernels locally
make test-yolo  # Replay INT8 layers with ONNX Runtime and count memory requests
```

The local tests run without an ONNX-MLIR build, Vitis or a board.

- [KV260 workflow](docs/workflow.md) covers setup, builds, deployment and board checks from the Mac.
- [Compiler and inference](docs/build.md) covers MyAccel, local inference and output comparisons.

`make clean` removes local outputs and keeps the sysroot, package cache,
Python environment and compiler build.
