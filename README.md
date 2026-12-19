# FLINT

FLINT compiles YOLOv5n for a local CPU or the Arm cores on a Kria KV260.
The MyAccel extension to ONNX-MLIR turns supported convolutions into calls to
a custom runtime. With XRT enabled, the runtime can send those calls to FPGA
kernels. Other layers run on the CPU.

## Start here

Install Git, Make, Bash and Clang with C++17 support. Then run these commands
from the repository root.

```sh
git submodule update --init --recursive
make test
make help
```

`make test` checks CPU convolution, simulated XRT dispatch, the C++ kernel
implementations and the KV260 scripts with mock tools. It runs without a
compiler build, Vitis or a board.

| Goal | Guide |
| --- | --- |
| Run the sample, build MyAccel or check INT8 fusion | [Compiler and inference](docs/build.md) |
| Cross-compile and package for Ubuntu arm64 | [AArch64 builds](docs/build.md#aarch64-builds) |
| Build an FPGA image, install firmware or profile on the board | [KV260 workflow](docs/kv260.md) |

## Repository layout

| Path | Contents |
| --- | --- |
| [models/](models/) | YOLOv5n source weights and the calibrated `yolov5n-int8.onnx` graph |
| [samples/](samples/) | Sample image for inference and output comparisons |
| [driver/](driver/) | C++ entry point for the compiled model |
| [hw/](hw/) | INT8 HLS kernels and standalone Vitis build scripts |
| [third_party/onnx-mlir](third_party/onnx-mlir) | Pinned compiler fork, MyAccel runtime and FP32 kernels |
| [scripts/](scripts/) | FPGA entry points and helpers for [YOLO](scripts/yolo/), [AArch64](scripts/aarch64/) and [KV260](scripts/kv260/) |
| [tests/](tests/) | Numerical checks, compiler checks and board tooling tests |

Use `make all` for the combined local and arm64 build previously launched by
`./compile.sh`. The two FPGA build targets are `make fpga-int8` and `make fpga-mixed`.

`make clean` removes `build/`, `hw/build/` and `hw/report/`, including any
sysroot or firmware stored there. `make distclean` also removes `.venv/` and
the local ONNX-MLIR compiler builds listed in the [Makefile](Makefile).
Both keep the tracked models, sample and submodule sources.
