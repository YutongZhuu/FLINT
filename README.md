# FLINT

FLINT uses MLIR to compile quantized YOLOv5n into a program for the Kria KV260.
The default FPGA design runs one frame per launch on a single compute
unit with a [pipelined 16-channel MAC array](docs/mac.md), from an INT8 image to
three raw detection heads. The compiler plans activation lifetimes, SRAM
placement, tiling and optional weight residency. The KV260 Arm CPU
resizes and quantizes RGB images, then decodes and filters detections
directly from the FPGA's output buffers.

## Run locally

On Apple Silicon, install the Xcode Command Line Tools and Python 3.9–3.12
with venv and pip. See [compiler setup](docs/compiler.md) for dependency
versions and custom paths. From the repository root, run

```sh
make compiler-deps
make test
make run-local
make compare-local
make run-local IMAGE=path/to/photo.jpg
make video-local VIDEO=path/to/clip.mp4
```

The local runner executes the HLS C++ source behind a mock XRT interface.
Open `detections.svg` in the printed run directory for labeled boxes.
`make compare-local` also writes a standalone `comparison.html` with both
timings. Use [`make compare`](docs/build.md#compare-cpu-and-fpga-detection)
on a configured KV260 to measure the actual speedup.
For [video](docs/build.md#compare-a-video), `make video-local` writes
`cpu.mp4` and `simulation.mp4` with boxes. `make video` uses the KV260
and writes `cpu.mp4` and `fpga.mp4`.

`make arm-check` also cross-links the Linux Arm runner against Ubuntu's
XRT packages without needing Vitis, a board or SSH. Its output stays in
`build/arm-check/`. Use `make build` with the board's XRT for deployment.
Use `make simulate` for the Python interpreter and `make sim-sweep` to
compare memory schedules. `make mac-profile` compares stage work across
8, 16 and 32 channels and benchmarks the INT8 graph on the local CPU.
See `make help` for the full list.

## Run on the KV260

The [200 MHz single-CU build](https://github.com/YutongZhuu/FLINT/pull/31#issuecomment-7986557269)
passed both board probes and reached 5.399 FPS with the default untiled
schedule. That run used the earlier INT8 weights and measured prepared
INT8 input through dense head readback.

Complete the [one-time setup](docs/workflow.md#one-time-setup).
For a camera and monitor attached to the board, run
[`python3 camera.py`](docs/build.md#live-camera) from the KV260 desktop.
Trusted board administrators can optionally run
[`make hls-deploy-setup`](docs/workflow.md#optional-passwordless-firmware-deployment)
to enable passwordless firmware deployment.

The commands below use the default 100 MHz clock. To reproduce the
[200 MHz configuration](docs/npu-hardware.md#verified-kv260-configuration),
replace the first line with its build command. **Deployment interrupts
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
