# FLINT

FLINT compiles quantized YOLOv5n into a program for the Kria KV260.
Each FPGA compute unit runs one frame per launch, from an INT8 image to
three raw detection heads. The compiler plans activation lifetimes, SRAM
placement, tiling and optional weight residency. The KV260 Arm CPU
resizes and quantizes RGB images, then decodes and filters detections
directly from the FPGA's output buffers.

## Run locally

Install Git, Make, Bash, Python 3 with venv and pip, and a C++17 compiler.
From the repository root, run

```sh
make test
make run-local
make run-local IMAGE=path/to/photo.jpg
```

The local runner executes the HLS C++ source behind a mock XRT interface.
Use `make simulate` for the Python interpreter and `make sim-sweep` to
compare memory schedules. See `make help` for the full list.

## Run on the KV260

Complete the [one-time setup](docs/workflow.md#one-time-setup).
Trusted board administrators can optionally run
[`make hls-deploy-setup`](docs/workflow.md#optional-passwordless-firmware-deployment)
to enable passwordless firmware deployment.

The following sequence builds the firmware and host software, then tests both
compute units and prints sample detections. **Deployment interrupts
anyone using the FPGA.**

```sh
make hls-build build hls-logs hls-fetch
make hls-deploy health probe run
make benchmark ASYNC=1
```

The [single-CU kernel](https://github.com/YutongZhuu/FLINT/pull/17#issuecomment-7971025526)
has run on a KV260. The on-board detector still needs hardware verification.

- [Build and run](docs/workflow.md) explains deployment, benchmarking and profiling.
- [Compilation and inference](docs/build.md) describes the program and host artifacts.
- [Instruction set and simulator](docs/simulator.md) covers the binary format, memory planner and traffic estimates.
- [Hardware](docs/npu-hardware.md) describes the command processor, transfers and diagnostics.
- [MAC array](docs/mac.md) explains the convolution datapath and operand reuse.
