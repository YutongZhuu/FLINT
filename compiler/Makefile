# Build from the repository root. See docs/compiler.md for dependencies.
MLIR_PREFIX ?= $(CURDIR)/toolchains/mlir
ORT_PREFIX ?= $(CURDIR)/toolchains/onnxruntime
inc := $(MLIR_PREFIX)/include
lib := $(MLIR_PREFIX)/lib
tblgen := $(MLIR_PREFIX)/bin/mlir-tblgen
config := $(MLIR_PREFIX)/bin/llvm-config
out := build/compiler
sources := $(wildcard compiler/*.cpp)
objects := $(patsubst compiler/%.cpp,$(out)/%.o,$(sources))
mlir := $(firstword $(wildcard $(lib)/libMLIR.dylib $(lib)/libMLIR.so $(lib)/libMLIR.*.dylib $(lib)/libMLIR.so.*))

build/flint-compile: $(objects)
	$(CXX) $^ -L$(ORT_PREFIX)/lib -Wl,-rpath,$(ORT_PREFIX)/lib -L$(lib) -Wl,-rpath,$(lib) \
	  $(mlir) $$($(config) --link-shared --libs support) \
	  -lonnx -lonnxruntime -lprotobuf -labsl_log_internal_check_op -labsl_log_internal_message -o $@

$(out)/Ops.h.inc: compiler/Flint.td compiler/Makefile
	@test -x "$(tblgen)" && test -n "$(mlir)" && test -f "$(ORT_PREFIX)/include/onnxruntime_cxx_api.h" || \
	  { echo 'Run make compiler-deps or set MLIR_PREFIX and ORT_PREFIX (see docs/compiler.md).' >&2; exit 1; }
	@mkdir -p $(@D)
	$(tblgen) -I $(inc) -gen-op-decls $< -o $@

$(out)/Ops.cpp.inc: compiler/Flint.td $(out)/Ops.h.inc
	$(tblgen) -I $(inc) -gen-op-defs $< -o $@

$(out)/Dialects.o: $(out)/Ops.cpp.inc
$(out)/%.o: compiler/%.cpp $(out)/Ops.h.inc compiler/Makefile
	$(CXX) -std=c++17 -O2 -Wall -Wextra -MMD -MP -isystem $(out) -Ihw/hls -isystem $(ORT_PREFIX)/include -isystem $(inc) \
	  -DONNX_ML -DONNX_NAMESPACE=onnx -c $< -o $@

-include $(objects:.o=.d)
