# Compiler and inference

Run commands from the checkout root after initializing submodules. The
[Makefile](../Makefile) uses FP32 for `make all` and INT8 for the
[KV260 workflow](kv260.md) with `make runtime`.
The two checked-in models serve different purposes.

| Input | Use |
| --- | --- |
| `models/yolov5n.onnx` | YOLOv5n v7.0 source. Make converts its FP16 tensors to FP32 under `build/`. |
| `models/yolov5n-int8.onnx` | Calibrated model with quantize/dequantize (QDQ) nodes and one decoded output. Use it for INT8 fusion and the KV260 INT8 image. |

The compiler uses scales and zero points already stored in the QDQ model.
Compiling the FP32 graph alone does not quantize it.

## Check the sample on a CPU

Make creates a Python virtual environment from [requirements.txt](../requirements.txt).
Install ONNX Runtime there for the optional reference run.

```sh
make input
.venv/bin/python -m pip install onnxruntime
.venv/bin/python scripts/yolo/inspect_onnxruntime_backend.py \
  models/yolov5n-int8.onnx build/bus-input.bin
```

The [preprocessor](../scripts/yolo/preprocess_yolo.py) letterboxes
`samples/bus.jpg` and writes normalized FP32 data in `[1, 3, 640, 640]` NCHW
order. The inspector reports the best raw candidate and writes the optimized
graph and CPU profile under `build/ort-inspect/`. On the bus image the highest
scoring prediction should be a person with a score near 0.8.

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
make run-local-myaccel
make verify-local-myaccel
.venv/bin/python scripts/yolo/postprocess_yolo.py samples/bus.jpg build/bus-myaccel.bin
make test-fusion
```

The [driver](../driver/yolo_driver.cpp) calls `run_main_graph` in the shared
library, which contains the weights. It reports the best raw candidate and
writes the first output tensor. The postprocessor applies class-wise nonmaximum
suppression to the `[1, 25200, 85]` predictions.

The FP32 verification looks for `my_conv_f32` in the emitted LLVM IR.
[The INT8 check](../tests/myaccel/test_qdq_fusion.sh) uses `--disable-recompose`
to keep neighboring convolutions separate. It expects 60 `my_conv_qdq_i8`
calls with INT8 outputs and zero FP32 convolution fallbacks. This checks the
compiler transformation. Runtime routing still depends on the layer and device.

On macOS, `RUNS=5 ./scripts/yolo/profile_ops.sh` profiles ONNX operations
using the same FP32 sample and writes the runs to `build/profile/`.

## AArch64 builds

For the KV260, use [the SSH workflow](kv260.md). To build a standalone CPU
archive, use Clang and LLD with an Ubuntu 22.04 arm64 sysroot. The fetcher uses
Python, `ar` and `tar` with support for the compression used by Ubuntu packages.

```sh
make sysroot-jammy
make package-aarch64
```

This produces `build/kria-yolo-myaccel.tar.gz` with the driver, model library,
sample tensor and Python image helpers. The target needs `libomp.so.5`.
The default runtime uses the CPU. For an optional arm64 container smoke test,
run `make run-aarch64-docker`. For FPGA execution follow the
[KV260 guide](kv260.md).

For a QDQ build, select the calibrated model and disable recomposition.

```sh
AARCH64_MODEL=models/yolov5n-int8.onnx ONNX_MLIR_DISABLE_RECOMPOSE=1 \
  make package-aarch64
```

Each package build uses the same output filenames. Copy the archive before
switching precision if you want both. On the target, extract the archive and
run from the extracted directory.

```sh
tar -xzf kria-yolo-myaccel.tar.gz
cd kria-yolo-myaccel
./build/yolo-myaccel-driver-aarch64 build/bus-input-aarch64.bin build/output.bin
python3 scripts/postprocess_yolo.py samples/bus.jpg build/output.bin
```

The last step requires NumPy and Pillow. To check an INT8 output against ONNX
Runtime, copy the raw output back to `build/output.bin` on the host. Use the
exact input from that run and the environment from the CPU check.

```sh
.venv/bin/python tests/compare_onnx_output.py models/yolov5n-int8.onnx \
  build/bus-input-aarch64.bin build/output.bin
```

The comparison reports finite values and error statistics. It does not apply
an accuracy threshold.
