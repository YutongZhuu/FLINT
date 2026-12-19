# Compiler and inference

Run commands from the checkout root after initializing submodules.
`make run-local` uses FP32 on the Mac. `make mlir-build` cross-compiles
INT8 for the [KV260](workflow.md). Both use the models in this checkout.

| Input | Use |
| --- | --- |
| `models/yolov5n.onnx` | YOLOv5n v7.0 source. Make converts its FP16 tensors to FP32 under `build/`. |
| `models/yolov5n-int8.onnx` | Calibrated model with quantize/dequantize (QDQ) nodes and one decoded output. Use it for INT8 fusion and the KV260 INT8 image. |

The compiler uses scales and zero points already stored in the QDQ model.
Compiling the FP32 graph alone does not quantize it.

## Build MyAccel

Use the [fork's LLVM instructions](https://github.com/YutongZhuu/onnx-mlir/blob/13a09d37c69c2aa54368628055c7068d96713d3e/docs/BuildOnLinuxOSX.md)
and its pinned LLVM revision. Point `LLVM_BUILD` at the resulting build tree.
For cross-compilation include the AArch64 target in your LLVM build. The C and
C++ include flags below let the runtime find the INT8 headers in this checkout.

```sh
export LLVM_BUILD=/absolute/path/to/llvm-project/build
compiler=third_party/onnx-mlir/build-host-exact
cmake -G Ninja -S third_party/onnx-mlir -B "$compiler" \
  -DCMAKE_BUILD_TYPE=Release -DONNX_MLIR_ACCELERATORS=MyAccel \
  -DLLVM_DIR="$LLVM_BUILD/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_BUILD/lib/cmake/mlir" \
  -DCMAKE_C_FLAGS="-I$PWD/hw/hls" -DCMAKE_CXX_FLAGS="-I$PWD/hw/hls"
cmake --build "$compiler" --config Release --target onnx-mlir
export ONNX_MLIR_BIN="$PWD/$compiler/Release/bin/onnx-mlir"
"$ONNX_MLIR_BIN" --version
```

If you already have a compatible compiler, set `ONNX_MLIR_BIN` to its path.

## Run and verify

```sh
make run-local
make test-fusion
```

`make run-local` prepares the FP32 model and sample input, compiles the model
and checks for `my_conv_f32` in the emitted LLVM IR. It runs the
[driver](../driver/yolo_driver.cpp) on `samples/bus.jpg`, saves the raw output
to `build/bus-myaccel.bin` and prints detections.

`make test-fusion` checks INT8 lowering. It expects 60 `my_conv_qdq_i8` calls
with INT8 outputs and zero FP32 convolution fallbacks. The compiler uses
`--disable-recompose` to keep neighboring convolutions separate.

On macOS, `RUNS=5 ./scripts/yolo/profile_ops.sh` profiles the same FP32 sample
after `make run-local` and writes the runs to `build/profile/`.

## Compare with ONNX Runtime

After a local run, use the prepared sample input for an INT8 CPU reference.

```sh
.venv/bin/python -m pip install onnxruntime
.venv/bin/python scripts/yolo/inspect_onnxruntime_backend.py \
  models/yolov5n-int8.onnx build/bus-input.bin
```

The inspector saves the optimized graph and CPU profile in `build/ort-inspect/`.
To check a [board run](workflow.md#build-and-run), use the directory printed by
`make run` so both tensors come from the same image.

```sh
result=build/run.XXXXXX
.venv/bin/python tests/compare_onnx_output.py models/yolov5n-int8.onnx \
  "$result/input.bin" "$result/output.bin"
```

The comparison reports finite values and error statistics without applying
an accuracy threshold.
