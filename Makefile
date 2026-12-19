MODEL_URL ?= https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx
MODEL := models/yolov5n.onnx
FP32_MODEL := build/yolov5n-fp32.onnx
LOCAL_MYACCEL_OUTPUT := build/yolov5n-myaccel.so
LOCAL_MYACCEL_DRIVER := build/yolo-myaccel-driver
AARCH64_MODEL ?= $(FP32_MODEL)
AARCH64_SYSROOT ?= build/aarch64-linux-jammy-sysroot
ONNX_MLIR_BIN ?= third_party/onnx-mlir/build-host-exact/Release/bin/onnx-mlir

.PHONY: all help model input test test-fusion local-myaccel run-local-myaccel \
        verify-local-myaccel sysroot-jammy cross-yolo-accelerator-aarch64 \
        package-aarch64 run-aarch64-docker fpga-int8 fpga-mixed clean distclean

all: local-myaccel package-aarch64

help:
	@printf '%s\n' \
	  'make test                         Native kernels, runtime and mocked KV260 tools' \
	  'make test-fusion                  Check INT8 lowering with ONNX-MLIR' \
	  'make input                        Prepare the sample image tensor' \
	  'make run-local-myaccel            Compile and run the FP32 sample' \
	  'make verify-local-myaccel         Check the compiled model and LLVM IR' \
	  'make sysroot-jammy                Fetch the Ubuntu arm64 sysroot' \
	  'make cross-yolo-accelerator-aarch64  Cross-compile AARCH64_MODEL' \
	  'make package-aarch64              Build the board archive' \
	  'make run-aarch64-docker           Run the arm64 sample in Docker' \
	  'make fpga-int8 / make fpga-mixed  Build the selected image with Vitis' \
	  'make clean                        Remove generated build outputs' \
	  'make distclean                    Also remove the venv and compiler builds'

test:
	./tests/myaccel/test_qdq_runtime.sh
	./scripts/test_myaccel_hls_kernels.sh
	./tests/myaccel/test_conv6x6_stem_int8_kernel.sh
	./tests/myaccel/test_fused_int8_kernel.sh
	./tests/test_kv260_build_helpers.sh

test-fusion:
	ONNX_MLIR_BIN="$(ONNX_MLIR_BIN)" ./tests/myaccel/test_qdq_fusion.sh

model: $(MODEL)

$(MODEL):
	@mkdir -p models
	curl --fail --location --retry 3 --output $@ $(MODEL_URL)

.venv/.requirements: requirements.txt
	python3 -m venv .venv
	.venv/bin/python -m pip install --quiet -r $<
	@touch $@

$(FP32_MODEL): $(MODEL) scripts/yolo/fp16_to_fp32.py .venv/.requirements
	@mkdir -p build
	.venv/bin/python scripts/yolo/fp16_to_fp32.py $< $@

input: build/bus-input.bin

build/bus-input.bin build/bus-input-aarch64.bin: samples/bus.jpg scripts/yolo/preprocess_yolo.py .venv/.requirements
	@mkdir -p build
	.venv/bin/python scripts/yolo/preprocess_yolo.py $< $@

local-myaccel: $(FP32_MODEL)
	ONNX_MLIR_BIN="$(ONNX_MLIR_BIN)" ./scripts/yolo/build_local.sh

run-local-myaccel: local-myaccel input
	./$(LOCAL_MYACCEL_DRIVER) build/bus-input.bin build/bus-myaccel.bin

verify-local-myaccel: local-myaccel
	test -s $(LOCAL_MYACCEL_OUTPUT)
	test -x $(LOCAL_MYACCEL_DRIVER)
	file $(LOCAL_MYACCEL_OUTPUT)
	file $(LOCAL_MYACCEL_DRIVER)
	rg 'my_conv_f32' build/yolov5n-myaccel.ll

sysroot-jammy:
	AARCH64_SYSROOT="$(AARCH64_SYSROOT)" ./scripts/aarch64/fetch_sysroot.sh

cross-yolo-accelerator-aarch64: $(AARCH64_MODEL)
	AARCH64_SYSROOT="$(AARCH64_SYSROOT)" \
	AARCH64_MODEL="$(AARCH64_MODEL)" \
	ONNX_MLIR_BIN="$(ONNX_MLIR_BIN)" \
	./scripts/aarch64/cross_compile.sh

package-aarch64: cross-yolo-accelerator-aarch64 build/bus-input-aarch64.bin
	./scripts/aarch64/package.sh

run-aarch64-docker: package-aarch64
	./scripts/aarch64/run_docker.sh

fpga-int8:
	./scripts/build_kv260_int8_only_xclbin.sh

fpga-mixed:
	./scripts/build_kv260_conv2d_xclbin.sh

clean:
	rm -rf build hw/build hw/report

distclean: clean
	rm -rf .venv third_party/onnx-mlir/build-myaccel \
	       third_party/onnx-mlir/build-host-exact \
	       third_party/onnx-mlir/build-host-cross
