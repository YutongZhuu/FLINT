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
make
make test
```

`make` shows the command list. `make test` checks the convolution runtime and C++ kernels locally.
It runs without an ONNX-MLIR build, Vitis or a board.

## KV260 from the Mac

Follow the [one-time setup](docs/kv260.md) and fill in `.env` from
[.env.example](.env.example). Run every step here.

```sh
make hls-build           # Start the remote build and disconnect
make mlir-build          # Cross-compile locally while Vitis runs
make hls-logs            # Follow progress, Ctrl-C to leave
make hls-fetch           # Download the finished firmware and reports
make hls-deploy          # Install and activate firmware on the KV260
make mlir-deploy         # Upload the runtime to the KV260
make health             # Check board readiness before loading the XCLBIN
make run                 # Run the sample on the KV260
```

For another image, use `make run IMAGE=path/to/photo.jpg`. After a software
change, use `make mlir-build mlir-deploy run` to reuse the active FPGA image.

| Goal | Guide |
| --- | --- |
| Build MyAccel, run the FP32 sample locally or check INT8 fusion | [Compiler and inference](docs/build.md) |
| Cross-compile, deploy firmware and run on the board | [KV260 workflow](docs/kv260.md) |

## Repository layout

| Path | Contents |
| --- | --- |
| [models/](models/) | YOLOv5n source weights and the calibrated `yolov5n-int8.onnx` graph |
| [samples/](samples/) | Sample image for inference and output comparisons |
| [driver/](driver/) | C++ entry point for the compiled model |
| [hw/hls/](hw/hls/) | INT8 HLS kernels |
| [third_party/onnx-mlir](third_party/onnx-mlir) | Pinned compiler fork, MyAccel runtime and FP32 kernels |
| [scripts/flint.sh](scripts/flint.sh) | Orchestrates [Mac](scripts/mac/), [Vitis](scripts/vitis/) and [KV260](scripts/kv260/) scripts over SSH |
| [tests/](tests/) | Convolution, compiler fusion and model output checks |

`make clean` removes local build outputs, bundles and results. It keeps the
arm64 sysroot, downloaded Ubuntu packages, Python environment and compiler builds.
