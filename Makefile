.DEFAULT_GOAL := help

# Keep chained commands such as make mlir-build mlir-deploy run in order.
.NOTPARALLEL:

workflow := hls-build hls-logs hls-fetch hls-deploy mlir-build mlir-deploy \
            health probe run benchmark profile sysroot-jammy run-local test-fusion clean
.PHONY: help test test-yolo simulate sim-sweep test-sim test-npu npu-run $(workflow)

help:
	@printf '%s\n' \
	  'Set SSH hosts and Vitis paths in .env (see .env.example).' \
	  '' \
	  'make hls-build       Start a dual MAC build (MIXED=1 adds FP32)' \
	  'make hls-build NPU=1 Build the FLNT v1 executor (NPU_KIB=256 NPU_CUS=2)' \
	  'make hls-logs        Follow the Vitis build log' \
	  'make hls-fetch       Download firmware and reports' \
	  'make hls-deploy      Install and activate firmware on the KV260' \
	  'make mlir-build      Cross-compile the INT8 runtime on this Mac' \
	  'make mlir-deploy     Upload the runtime to the KV260' \
	  'make health          Check KV260 readiness without loading an XCLBIN' \
	  'make probe           Check both MAC instances against a CPU reference' \
	  'make run             Run on the KV260 (IMAGE=path or CPU=1)' \
	  'make benchmark       Time warm inference (WARMUP=1 RUNS=10, CPU=1 or ASYNC=1)' \
	  'make profile         Benchmark with XRT profiling and fetch results' \
	  '' \
	  'make sysroot-jammy   Fetch the Ubuntu arm64 sysroot' \
	  'make run-local       Compile, verify and run the FP32 sample locally' \
	  'make test            Check native kernels and runtime' \
	  'make test-yolo       Replay all INT8 layers with ONNX Runtime' \
	  'make simulate        Compile and verify one experimental NPU program' \
	  'make sim-sweep       Compare SRAM, tiling and placement schedules' \
	  'make test-sim        Check the ISA and simulator against native MACs and ONNX' \
	  'make test-npu        Execute programs on native NPU kernels and a mock XRT board' \
	  'make npu-run         Check the NPU firmware on the KV260 with two frames per CU' \
	  'make test-fusion     Check INT8 lowering with ONNX-MLIR' \
	  'make clean           Remove local outputs and keep the sysroot' \
	  'make help            Show these commands'

mlir-build test-fusion: .venv/.onnxruntime

$(workflow):
	@./scripts/flint.sh $@

test:
	./tests/myaccel/test_qdq_runtime.sh
	./scripts/test_myaccel_hls_kernels.sh

test-yolo: build/bus-input.bin .venv/.onnxruntime
	.venv/bin/python tests/test_yolo.py
	./tests/myaccel/test_residency.sh

simulate: build/bus-input.bin .venv/.onnxruntime
	.venv/bin/python -m scripts.npu compile --verify build/bus-input.bin $(SIM_ARGS)

sim-sweep: .venv/.onnxruntime
	.venv/bin/python -m scripts.npu sweep $(SIM_ARGS)

mac_headers := hw/hls/MacCore.h hw/hls/MacInt8.h hw/hls/Int8Requantize.h
npu_sources := hw/hls/Npu.cpp hw/hls/Npu.h hw/hls/NpuVectors.h $(mac_headers)
npu_flags := -std=c++14 -O3 -Wno-unknown-pragmas

build/npu/mac.so: hw/hls/MacInt8.cpp $(mac_headers)
	@mkdir -p $(@D)
	$(CXX) -std=c++17 -O3 -Wno-unknown-pragmas -DFLINT_MAC_TEST_IO -fPIC -shared $< -o $@

test-sim: build/bus-input.bin .venv/.onnxruntime build/npu/mac.so
	.venv/bin/python -m unittest discover -s tests -p 'test_npu.py' -v

build/npu/engine%.so: $(npu_sources)
	@mkdir -p $(@D)
	$(CXX) $(npu_flags) -DFLINT_NPU_KIB=$* -DFLINT_MAC_TEST_IO -fPIC -shared $< -o $@

build/npu/second.o: $(npu_sources)
	@mkdir -p $(@D)
	$(CXX) $(npu_flags) -Dflint_npu=fake_npu_2 -c $< -o $@

build/npu/runner: driver/npu_runner.cpp $(npu_sources) build/npu/second.o \
                  tests/npu/native/xrt/xrt_kernel.h tests/myaccel/native/xrt/xrt_bo.h \
                  tests/myaccel/native/xrt/xrt_device.h
	$(CXX) -std=c++17 -O3 -Wno-unknown-pragmas -Ihw/hls -Itests/npu/native -Itests/myaccel/native \
		$< hw/hls/Npu.cpp build/npu/second.o -o $@

test-npu: build/bus-input.bin .venv/.onnxruntime build/npu/engine256.so build/npu/engine512.so build/npu/runner
	.venv/bin/python -m unittest discover -s tests -p 'test_npu_hw.py' -v

npu-run: build/bus-input.bin .venv/.onnxruntime
	@./scripts/flint.sh npu-run $(SIM_ARGS)

.venv/.onnxruntime: .venv/.requirements
	.venv/bin/python -m pip install --quiet onnxruntime
	@touch $@

run-local: build/yolov5n-fp32.onnx build/bus-input.bin

.venv/.requirements: requirements.txt
	python3 -m venv .venv
	.venv/bin/python -m pip install --quiet -r $<
	@touch $@

build/yolov5n-fp32.onnx: models/yolov5n.onnx scripts/yolo/fp16_to_fp32.py .venv/.requirements
	.venv/bin/python scripts/yolo/fp16_to_fp32.py $< $@

build/bus-input.bin: samples/bus.jpg scripts/yolo/preprocess_yolo.py .venv/.requirements
	@mkdir -p build
	.venv/bin/python scripts/yolo/preprocess_yolo.py $< $@
