# Compilation and inference

`make build` produces a self-contained FLNT program for the quantized
YOLOv5n graph and compiles a standalone Arm XRT runner. The FPGA executes
all 60 convolutions, 57 SiLUs, seven residual adds, pooling, resizing and
channel joins. The host performs only the endpoint operations during
ordinary inference.

## Artifacts

The Mac stores a successful build in `build/kv260/`. The [MLIR compiler](compiler.md)
emits the accelerator program. The [host tools](../scripts/npu/host.py)
export the boundary subgraphs from the original model so the input scale,
zero point and detection decoder match its calibration.

| File | Purpose |
| --- | --- |
| `program.flint` | Executable commands, I/O descriptors and packed model parameters |
| `npu_runner` | Arm executable linked against the board's XRT version |
| `quantize.onnx`, `decode.onnx` | Mac input and output subgraphs |
| `reference.onnx` | Original graph for the independent probe check |
| `commands.txt`, `plan.json`, `traffic.csv` | Instruction listing, placement and logical requests |

For each command the Mac letterboxes the supplied image to 640×640 RGB.
[Host processing](../scripts/npu/host.py) runs only the input quantizer
before launch. The runner receives packed INT8 input, the program and the
requested execution mode. It writes the detection heads in descriptor
order. The Mac runs the decoder on those exact heads, then applies the
confidence threshold and class-wise non-maximum suppression and prints
coordinates in the original image.

## Reproduce a result

```sh
make run-local
make run
```

Each invocation prints a new `build/run.*/` directory. It contains the
compiled program and reports, `input.bin` (FP32 image), `images.i8`
(quantized inputs), `heads.i8`, `output.bin` (decoded FP32 predictions)
and `run.log`. A probe also stores `inverse.bin` for its second input.
To compare an ordinary run against the bundled calibration, substitute
the printed results path for `DIR`.

```sh
.venv/bin/python tests/compare_onnx_output.py models/yolov5n-int8.onnx \
  DIR/input.bin DIR/output.bin --max-abs 0 --min-detection-iou 0.999
```

The native `make run-local` path builds the C++ executor and a mock XRT
runner using the same host endpoints. It needs neither the Arm toolchain
nor FPGA access. `make test` also checks malformed programs, convolution
tails, signed lookups, simulated transfer counts and weight reuse. Use
`make test SWEEP=1` for the extended native schedule sweep.
