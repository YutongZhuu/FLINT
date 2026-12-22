#pragma once
#include "Npu.h"
#include "xrt/xrt_bo.h"
#include <string>

// A second translation unit gives the second CU private static storage.
extern "C" void fake_npu_2(const flint::ProgramBeat *, uint32_t *, uint32_t *,
    uint32_t, uint32_t, uint64_t);
enum { ERT_CMD_STATE_COMPLETED = 4 };

namespace xrt {
struct run {
  int wait(unsigned) { return ERT_CMD_STATE_COMPLETED; }
  void abort() { assert(false); }
};
struct kernel {
  bool first;
  unsigned launches = 0;
  kernel(device &, const uuid &, const std::string &name)
      : first(name == "flint_npu:{flint_npu_1}") {
    assert(first || name == "flint_npu:{flint_npu_2}");
  }
  int group_id(int i) const { return i; }
  run operator()(bo &program, bo &arena, bo &status, uint32_t bytes,
      uint32_t capacity, uint64_t tag) {
    assert((bytes + 31) / 32 * 32 == 4 * program.fpga.size() && capacity == 4 * arena.fpga.size());
    for (size_t i = bytes / 4; i < program.fpga.size(); ++i)
      assert(program.fpga[i] == 0);
    assert(status.fpga.size() == 4);
    // Assert the sync budget independently of the resulting head values.
    const auto *p = program.fpga.data();
    const auto header = flint::decodeHeader(p);
    const auto image = flint::decodeRegion(p + 8);
    size_t outputBytes = 0;
    for (unsigned i = 0; i < header.outputs; ++i)
      outputBytes += flint::decodeRegion(p + 12 + i * 4).size();
    assert(program.to_device == 4 * program.fpga.size() && !program.from_device);
    assert(arena.to_device == (launches + 1) * image.size());
    assert(arena.from_device == launches * outputBytes);
    assert(!status.to_device && status.from_device == launches * 16);
    assert(bool(tag & flint::Reload) == (launches == 0));
    ++launches;
    std::vector<flint::ProgramBeat> beats(program.fpga.size() / flint::ProgramLanes);
    std::memcpy(beats.data(), program.fpga.data(), program.to_device);
    (first ? flint_npu : fake_npu_2)(beats.data(), arena.fpga.data(),
        status.fpga.data(), bytes, capacity, tag);
    return {};
  }
};
} // namespace xrt
