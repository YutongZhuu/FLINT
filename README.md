# FLINT

FLINT compiles YOLOv5n for a local CPU or a Kria KV260. On the board, the
[MyAccel runtime](third_party/onnx-mlir) uses XRT to offload supported
convolutions to [FPGA kernels](hw/hls/). Other layers run on the Arm CPU.

## Start here

Install Git, Make, Bash, patch and Clang with C++17 support. Run these commands
from the repository root.

```sh
git submodule update --init --recursive
make        # List commands
make test   # Check the runtime and kernels locally
```

The local tests run without an ONNX-MLIR build, Vitis or a board.
For an additional check, `make test-yolo` installs Python dependencies in
`.venv` and compares all 60 native INT8 convolutions with ONNX Runtime.

- [KV260 workflow](docs/workflow.md) covers setup, builds, deployment and board checks from the Mac.
- [Compiler and inference](docs/build.md) covers MyAccel, local inference and output comparisons.

`make clean` removes local outputs and keeps the sysroot, package cache,
Python environment and compiler build.
