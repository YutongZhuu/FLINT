.DEFAULT_GOAL := help
.NOTPARALLEL:

workflow := hls-build hls-relink hls-logs hls-fetch hls-deploy-setup hls-deploy health sysroot-jammy clean
inference := run-local run probe benchmark profile
.PHONY: help build test simulate sim-sweep profile-suite $(inference) $(workflow)

help:
	@printf '%s\n' \
	  'make test            Run local compiler, kernel, host and runner checks (SWEEP=1 for 120 more schedules)' \
	  'make run-local       Run the native kernel and print detections (IMAGE=path)' \
	  'make simulate        Verify a program against ONNX Runtime (SIM_ARGS=...)' \
	  'make sim-sweep       Compare placement and tiling schedules' \
	  '' \
	  'Set SSH hosts and Vitis paths in .env (see .env.example).' \
	  'make sysroot-jammy   Fetch the Ubuntu arm64 sysroot' \
	  'make hls-build       Start Vitis firmware build (SRAM_KIB=256 CUS=2)' \
	  'make hls-relink      Retry implementation with the last matching kernel (VITIS_STRATEGY=...)' \
	  'make build           Compile the FLNT program, host endpoints and Arm XRT runner' \
	  'make hls-logs        Follow the Vitis job until it finishes' \
	  'make hls-fetch       Download firmware and reports, or diagnostics after a failed build' \
	  'make hls-deploy-setup  Enable passwordless FLINT deployment on the KV260 once' \
	  'make hls-deploy      Install and activate firmware on the KV260' \
	  'make health          Check KV260 readiness without loading an XCLBIN' \
	  'make probe           Check two frames on every compute unit' \
	  'make run             Run on the KV260 and print detections (IMAGE=path)' \
	  'make benchmark       Time warm frames (WARMUP=1 RUNS=10 ASYNC=0)' \
	  'make profile         Benchmark with XRT profiling and fetch results' \
	  'make profile-suite   Compare KV260 schedules and write build/profile-comment.md' \
	  'make clean           Remove local outputs and keep the sysroot'

$(workflow):
	@./scripts/flint.sh $@

run-local: build/npu/runner
build $(inference): .venv/.onnxruntime
	@./scripts/flint.sh $@ $(SIM_ARGS)

test: build/bus-input.bin .venv/.onnxruntime build/npu/engine256.so build/npu/engine512.so build/npu/runner build/npu/detector
	@.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v

simulate: build/bus-input.bin .venv/.onnxruntime
	@.venv/bin/python -m scripts.npu compile --verify build/bus-input.bin $(SIM_ARGS)

sim-sweep: .venv/.onnxruntime
	@.venv/bin/python -m scripts.npu sweep $(SIM_ARGS)

profile-suite: .venv/.onnxruntime
	@.venv/bin/python -m scripts.profile_suite

kernel := hw/hls/Npu.cpp hw/hls/Npu.h hw/hls/ProgramBlock.h hw/hls/NpuVectors.h hw/hls/MacCore.h hw/hls/Int8Requantize.h
native_flags := -O3 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-label

build/npu/engine%.so: $(kernel)
	@mkdir -p $(@D)
	$(CXX) -std=c++14 $(native_flags) -DFLINT_NPU_KIB=$* -DFLINT_MAC_TEST_IO -fPIC -shared $< -o $@

# The native runner can execute either supported program size. The schedule
# still limits the actual SRAM used by the program (256 KiB by default).
build/npu/second.o: $(kernel) Makefile
	@mkdir -p $(@D)
	$(CXX) -std=c++14 $(native_flags) -DFLINT_NPU_KIB=512 -Dflint_npu=fake_npu_2 -c $< -o $@

host_flags := -std=c++17 $(native_flags) -ffp-contract=off -Ihw/hls -Idriver
build/npu/detector: tests/npu/detector.cpp driver/Detector.cpp driver/Detector.h hw/hls/Npu.h
	@mkdir -p $(@D)
	$(CXX) $(host_flags) $< driver/Detector.cpp -o $@

build/npu/runner: driver/npu_runner.cpp driver/Detector.cpp driver/Detector.h $(kernel) build/npu/second.o $(wildcard tests/npu/native/xrt/*.h)
	$(CXX) $(host_flags) -DFLINT_NPU_KIB=512 -Itests/npu/native \
		$< driver/Detector.cpp hw/hls/Npu.cpp build/npu/second.o -o $@

.venv/.onnxruntime: .venv/.requirements
	.venv/bin/python -m pip install --quiet onnxruntime
	@touch $@

.venv/.requirements: requirements.txt
	python3 -m venv .venv
	.venv/bin/python -m pip install --quiet -r $<
	@touch $@

build/bus-input.bin: samples/bus.jpg scripts/yolo/preprocess_yolo.py .venv/.requirements
	@mkdir -p build
	@.venv/bin/python scripts/yolo/preprocess_yolo.py $< $@
