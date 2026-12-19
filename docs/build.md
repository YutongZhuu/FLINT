# Compiler and inference

Run these commands from the repository root after [initializing submodules](../README.md#start-here).

## Build MyAccel

If you already have an ONNX-MLIR build with MyAccel, set `ONNX_MLIR_BIN` in
`.env` and skip the compiler build.

Build the [fork's pinned LLVM revision](https://github.com/YutongZhuu/onnx-mlir/blob/13a09d37c69c2aa54368628055c7068d96713d3e/docs/BuildOnLinuxOSX.md#mlir).
For the KV260, include AArch64 in `LLVM_TARGETS_TO_BUILD`. Then point
`LLVM_BUILD` at the resulting build directory.

```sh
export LLVM_BUILD=/absolute/path/to/llvm-project/build
compiler=third_party/onnx-mlir/build-host-exact
cmake -G Ninja -S third_party/onnx-mlir -B "$compiler" \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_BUILD_TYPE=Release -DONNX_MLIR_ACCELERATORS=MyAccel \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DCMAKE_C_FLAGS="-I$PWD/hw/hls" -DCMAKE_CXX_FLAGS="-I$PWD/hw/hls"
cmake --build "$compiler" --config Release --target onnx-mlir
"$compiler/Release/bin/onnx-mlir" --version
```

## Run and verify

```sh
make run-local
make test-fusion
```

`make run-local` converts `models/yolov5n.onnx` from FP16 to FP32 and checks
for `my_conv_f32` in the LLVM IR. The [driver](../driver/yolo_driver.cpp) runs
on `samples/bus.jpg`. Results go to `build/bus-myaccel.bin`.

`make test-fusion` and `make mlir-build` use the calibrated quantize/dequantize
graph in `models/yolov5n-int8.onnx`. The test checks native `-O0` and the
optimized Cortex-A53 flags. Each must yield 60 `my_conv_qdq_i8` calls
with INT8 destinations and zero FP32 convolution fallbacks.

The board build and native tests apply [FLINT's runtime and probe changes](../scripts/myaccel.patch)
to build copies of the pinned MyAccel sources. The submodule stays unchanged.
When updating its revision, recheck the patch and rerun `make test test-yolo`.

After a local run on macOS, `./scripts/yolo/profile_ops.sh` saves FP32 operation
timings to `build/profile/`. Export `ONNX_MLIR_BIN` for a custom compiler
path because this script skips `.env`.

## Compare with ONNX Runtime

After a [KV260 run](workflow.md#build-and-run), replace `build/run.XXXXXX`
with the directory printed by `make run`. Use the same input for both checks.

```sh
result=build/run.XXXXXX
model=models/yolov5n-int8.onnx
.venv/bin/python -m pip install onnxruntime
.venv/bin/python tests/compare_onnx_output.py "$model" "$result/input.bin" "$result/output.bin"
.venv/bin/python scripts/yolo/inspect_onnxruntime_backend.py "$model" "$result/input.bin"
```

The comparison fails on invalid sizes or nonfinite values. Add `--max-abs`
and/or `--max-rmse` with numeric limits to enforce error thresholds.
`--min-detection-iou 0.95` also checks the detection count and matches
each reference box to a distinct prediction of the same class after NMS.
Choose thresholds for the dataset and repeat with several input images.
The inspector saves the optimized graph and CPU profile in `build/ort-inspect/`.
