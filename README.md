# FLINT

FLINT uses MLIR to compile quantized YOLOv5n into a program for the Kria KV260.
The default FPGA design runs one frame per launch on a single compute
unit with a [pipelined 16-channel MAC array](docs/mac.md), from an INT8 image to
three raw detection heads. The compiler plans activation lifetimes, SRAM
placement, tiling and optional weight residency. The Mac quantizes the
input, decodes the heads and prints detections.

## Run locally

On Apple Silicon, install the Xcode Command Line Tools and Python 3.9–3.12
with venv and pip. See [compiler setup](docs/compiler.md) for dependency
versions and custom paths. From the repository root, run

```sh
make compiler-deps
make test
make run-local
make run-local IMAGE=path/to/photo.jpg
```

The local runner executes the HLS C++ source behind a mock XRT interface.
Use `make simulate` for the Python interpreter and `make sim-sweep` to
compare memory schedules. `make mac-profile` compares stage work across
8, 16 and 32 channels and benchmarks the INT8 graph on the local CPU.
See `make help` for the full list.

## Run on the KV260

**Hardware validation is blocked.** At 200 MHz the [16-channel probes timed
out and the 32-channel build missed timing](https://github.com/YutongZhuu/FLINT/pull/18#issuecomment-7979264387).
Keep the working PR #17 image on the board while running the
[16-channel RTL diagnostic](docs/npu-hardware.md#profile-the-pipeline).

Complete the [one-time setup](docs/workflow.md#one-time-setup).
Trusted board administrators can optionally run
[`make hls-deploy-setup`](docs/workflow.md#optional-passwordless-firmware-deployment)
to enable passwordless firmware deployment.

After RTL validation, the following sequence builds firmware and host software, then checks
two frames and prints sample detections. **Deployment interrupts
anyone using the FPGA.**

```sh
make hls-build build hls-logs hls-fetch
make hls-deploy health probe run
make benchmark
```

See the [build options](docs/workflow.md#configuration)
for other array widths and the optional dual-CU design.

- [Build and run](docs/workflow.md) explains deployment, benchmarking and profiling.
- [MLIR compiler](docs/compiler.md) explains the two dialects and how to inspect or reassemble the IR.
- [Compilation and inference](docs/build.md) describes the program and host artifacts.
- [Instruction set and simulator](docs/simulator.md) covers the binary format, memory planner and traffic estimates.
- [Hardware](docs/npu-hardware.md) describes the command processor, transfers and diagnostics.
- [MAC array](docs/mac.md) explains the convolution datapath and operand reuse.
