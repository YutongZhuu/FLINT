# Compilation and inference

`make build` runs the [MLIR compiler](compiler.md) and builds the Arm XRT
runner in `build/kv260/`. The [host tools](../scripts/npu/host.py) extract
the input quantizer and detection tables from the same ONNX model.
Rebuild after changing the host code. The detector uses FLNT v1 firmware.

| File | Purpose |
| --- | --- |
| `program.flint` | Commands, I/O descriptors and packed model parameters |
| `npu_runner` | Arm executable linked against the board's XRT version |
| `detector.bin` | Calibrated RGB, probability and box-size tables plus labels |
| `quantize.onnx`, `decode.onnx`, `reference.onnx` | Independent dense verification on the Mac |
| `commands.txt`, `plan.json`, `traffic.csv` | Instruction listing, placement and logical requests |

## Run the detector

`make run IMAGE=photo.jpg` unpacks the image to original RGB pixels on the
Mac. On the KV260, the [Arm detector](../driver/Detector.cpp) letterboxes
to 640×640, quantizes to INT8 and launches CU 1. The FPGA writes three
dense heads. The CPU scans 25,200 objectness scores in the synchronized
XRT buffer and skips candidates whose best possible score is below 0.25.
It applies class-wise NMS at IoU 0.45 and returns boxes in original pixels.

To run directly on the KV260, copy the first three files above and an
8-bit RGB PPM (P6, LF header, no comments). Use the installed SRAM size
and CU count from `build-info`. For a 256 KiB, single-CU image, run

```sh
./npu_runner /lib/firmware/xilinx/flint/flint.xclbin program.flint frame.ppm 256 1 run detector.bin
```

`make run-local` uses the same CPU code and native kernel with mock XRT.
Both Make targets save the program, reports and `run.log` in the printed
`build/run.*/` directory. The log includes stage timings and detections.

## Verify dense results

`make probe` checks the image and its inverse against the simulator and
ONNX Runtime. Probe, benchmark and profile runs retain `input.bin` (FP32),
`images.i8`, `heads.i8` and `output.bin` (decoded FP32 predictions). The
probe also saves `inverse.bin`. To compare the first frame again, substitute
the printed run directory for `DIR`.

```sh
.venv/bin/python tests/compare_onnx_output.py models/yolov5n-int8.onnx \
  DIR/input.bin DIR/output.bin --max-abs 0 --min-detection-iou 0.999
```
