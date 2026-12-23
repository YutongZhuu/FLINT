.DEFAULT_GOAL := help
.NOTPARALLEL:

.PHONY: compiler compiler-deps arm-check
compiler-deps:
	@bash compiler/setup.sh

compiler:
	@$(MAKE) -f compiler/Makefile build/flint-compile

arm-check: build/arm-check/sysroot/.ready
	@./scripts/mac/cross_compile.sh --check
	@echo "FLINT_OUTPUT stage=arm-check path=build/arm-check/npu_runner"

build/arm-check/sysroot/.ready: scripts/mac/fetch_sysroot.py
	@python3 $< --check
	@touch $@

workflow := hls-build hls-relink hls-logs hls-fetch hls-deploy-setup hls-deploy health sysroot-jammy clean
inference := run-local stream-local compare-local video-local run stream compare video probe benchmark profile
.PHONY: help build test simulate sim-sweep profile-suite tile-suite mac-profile hls-cosim $(inference) $(workflow)

help:
	@printf '%s\n' \
	  'make compiler-deps   Install local compiler tools on Apple Silicon' \
	  'make arm-check       Cross-link the Arm runner against public XRT without a board' \
	  'make compiler        Build the native MLIR compiler' \
	  'make test            Run local compiler, kernel, host and runner checks (SWEEP=1 for 120 more schedules)' \
	  'make run-local       Run the native kernel and print detections (IMAGE=path)' \
	  'make compare-local   Check CPU-only detection against native HLS simulation' \
	  'make video-local     Replay CPU and simulated detection side by side (VIDEO=clip.mp4)' \
	  'make stream-local    Compare serial and overlapping RGB replay with mock XRT' \
	  'make mac-profile     Compare pipeline work and local ONNX Runtime CPU latency' \
	  'make hls-cosim       Run RTL on the Vitis host (COSIM_CASE=minimal, diagnose or full)' \
	  'make simulate        Verify a program against ONNX Runtime (SIM_ARGS=...)' \
	  'make sim-sweep       Compare placement and tiling schedules' \
	  '' \
	  'Set SSH hosts and Vitis paths in .env (see .env.example).' \
	  'make sysroot-jammy   Fetch the Ubuntu arm64 sysroot' \
	  'make hls-build       Start Vitis firmware build (SRAM_KIB=256 CUS=1 MAC_CHANNELS=16)' \
	  'make hls-relink      Retry implementation with the last matching kernel (VITIS_STRATEGY=...)' \
	  'make build           Compile the FLNT program, host endpoints and Arm XRT runner' \
	  'make hls-logs        Follow the Vitis job until it finishes' \
	  'make hls-fetch       Download firmware and reports, or diagnostics after a failed build' \
	  'make hls-deploy-setup  Enable passwordless FLINT deployment on the KV260 once' \
	  'make hls-deploy      Install and activate firmware on the KV260' \
	  'make health          Check KV260 readiness without loading an XCLBIN' \
	  'make probe           Check two frames on every compute unit' \
	  'make run             Run on the KV260 and print detections (IMAGE=path)' \
	  'make compare         Compare KV260 CPU-only and FPGA detection (WARMUP=1 RUNS=3)' \
	  'make video           Replay CPU and FPGA detection (VIDEO=clip.mp4 RUNS=30 PERIOD_MS=200)' \
	  'make stream          Replay RGB frames on CU 1 (FRAMES=dir RUNS=10 PERIOD_MS=200)' \
	  'make benchmark       Time warm frames (WARMUP=1 RUNS=10 ASYNC=0)' \
	  'make profile         Benchmark with XRT profiling and fetch results' \
	  'make profile-suite   Compare KV260 schedules and write build/profile-comment.md' \
	  'make tile-suite      Time all 16 tile combinations on one KV260 CU' \
	  'make clean           Remove local outputs and keep the sysroot'

$(workflow):
	@./scripts/flint.sh $@

build run-local stream-local compare-local video-local test simulate sim-sweep profile-suite tile-suite mac-profile: compiler
ifneq ($(strip $(SIM_ARGS)),)
run stream compare video probe benchmark profile: compiler
endif
run-local stream-local compare-local video-local: build/npu/runner
video video-local: .venv/.video
build $(inference): .venv/.requirements
	@./scripts/flint.sh $@ $(SIM_ARGS)

test: build/bus-input.bin build/npu/engine256.so build/npu/engine512.so \
      build/npu/engine256x8.so build/npu/engine256x32.so build/npu/runner build/npu/runner-dual \
      build/npu/cosim build/npu/detector
	@build/npu/cosim full
	@build/npu/cosim diagnose
	@.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v

simulate: .venv/.requirements
	@.venv/bin/python -m scripts.npu compile --verify samples/bus.jpg $(SIM_ARGS)

sim-sweep: .venv/.requirements
	@.venv/bin/python -m scripts.npu sweep $(SIM_ARGS)

hls-cosim:
	@if command -v vitis-run >/dev/null 2>&1; then \
	  vitis-run --mode hls --tcl scripts/vitis/cosim.tcl; \
	else \
	  vitis_hls -f scripts/vitis/cosim.tcl; \
	fi

mac-profile: build/bus-input.bin
	@.venv/bin/python -m scripts.npu.pipeline

profile-suite: .venv/.requirements
	@.venv/bin/python -m scripts.profile_suite

tile-suite: build/bus-input.bin
	@.venv/bin/python -m scripts.tile_suite

kernel := hw/hls/Npu.cpp hw/hls/Npu.h hw/hls/ProgramBlock.h hw/hls/NpuVectors.h hw/hls/MacCore.h hw/hls/Int8Requantize.h tests/npu/native/hls_stream.h
native_flags := -Itests/npu/native -O3 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-label

build/npu/cosim: tests/npu/cosim.cpp $(kernel) Makefile
	@mkdir -p $(@D)
	$(CXX) -std=c++14 $(native_flags) -Ihw/hls $< hw/hls/Npu.cpp -o $@

build/npu/engine%x8.so build/npu/runner-dual build/npu/second.o: width_flag := -DFLINT_MAC_CHANNELS=8
build/npu/engine%x32.so: width_flag := -DFLINT_MAC_CHANNELS=32
build/npu/engine%.so: $(kernel) Makefile
	@mkdir -p $(@D)
	$(CXX) -std=c++14 $(native_flags) $(width_flag) -DFLINT_NPU_KIB=$(firstword $(subst x, ,$*)) \
		-DFLINT_MAC_TEST_IO -fPIC -shared $< -o $@

# The native runner can execute either supported program size. The schedule
# still limits the actual SRAM used by the program (256 KiB by default).
build/npu/second.o: $(kernel) Makefile
	@mkdir -p $(@D)
	$(CXX) -std=c++14 $(native_flags) $(width_flag) -DFLINT_NPU_KIB=512 -Dflint_npu=fake_npu_2 -c $< -o $@

host_flags := -std=c++17 $(native_flags) -ffp-contract=off -Ihw/hls -Idriver
build/npu/detector: tests/npu/detector.cpp driver/Detector.cpp driver/Detector.h hw/hls/Npu.h hw/hls/Int8Requantize.h Makefile
	@mkdir -p $(@D)
	$(CXX) $(host_flags) $< driver/Detector.cpp -o $@

build/npu/runner build/npu/runner-dual: driver/npu_runner.cpp driver/Detector.cpp driver/Detector.h driver/Replay.h driver/Cpu.h $(kernel) $(wildcard tests/npu/native/xrt/*.h) Makefile
	@mkdir -p $(@D)
	$(CXX) $(host_flags) $(width_flag) $(mock_flag) -pthread -DFLINT_NPU_KIB=512 \
		$< driver/Detector.cpp hw/hls/Npu.cpp $(filter %.o,$^) -o $@

build/npu/runner-dual: mock_flag := -DFLINT_MOCK_DUAL
build/npu/runner-dual: build/npu/second.o

.venv/.requirements: requirements.txt
	python3 -m venv .venv
	.venv/bin/python -m pip install --quiet -r $<
	@touch $@

.venv/.video: .venv/.requirements
	@if ! command -v ffmpeg >/dev/null; then \
		.venv/bin/python -m pip install --quiet imageio-ffmpeg==0.6.0 && touch $@; \
	fi

build/bus-input.bin: samples/bus.jpg scripts/yolo/preprocess_yolo.py .venv/.requirements
	@mkdir -p build
	@.venv/bin/python scripts/yolo/preprocess_yolo.py $< $@
