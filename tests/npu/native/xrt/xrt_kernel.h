#pragma once
#include "Npu.h"
#include "xrt/xrt_bo.h"
#include <string>

#ifdef FLINT_MOCK_DUAL
// A second translation unit gives the second CU private static storage.
extern "C" void fake_npu_2(const flint::ProgramBeat *, uint32_t *, uint32_t *,
    uint32_t, uint32_t, uint64_t);
#endif
enum { ERT_CMD_STATE_COMPLETED = 4 };

namespace xrt {
struct run {
  int wait(unsigned) { return ERT_CMD_STATE_COMPLETED; }
  void abort() { assert(false); }
};
struct kernel {
  decltype(&flint_npu) launch = flint_npu;
  unsigned launches = 0;
  kernel(device &, const uuid &, const std::string &name) {
#ifdef FLINT_MOCK_DUAL
    if (name == "flint_npu:{flint_npu_2}") {
      launch = fake_npu_2;
      return;
    }
#endif
    assert(name == "flint_npu:{flint_npu_1}");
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
    for (unsigned i = 0; i < header.outputs; ++i) {
      auto r = flint::decodeRegion(p + 12 + i * 4);
      unsigned n = r.size();
      for (unsigned pc = 0; pc < header.commands; ++pc) {
        auto cmd = flint::decodeCommand(p + header.code() + pc * 16);
        if (cmd.op == flint::Detect && cmd.dst == r.address)
          n = 4 + arena.fpga[r.word()] * 12;
      }
      outputBytes += n;
    }
    assert(program.to_device == 4 * program.fpga.size() && !program.from_device);
    assert(arena.to_device == (arena.launches + 1) * image.size());
    assert(arena.from_device == (arena.launches ? outputBytes : 0));
    arena.from_device = 0;
    ++arena.launches;
    assert(!status.to_device && status.from_device == launches * 16);
    assert(bool(tag & flint::Reload) == (launches == 0));
    ++launches;
    std::vector<flint::ProgramBeat> beats(program.fpga.size() / flint::ProgramLanes);
    std::memcpy(beats.data(), program.fpga.data(), program.to_device);
    launch(beats.data(), arena.fpga.data(), status.fpga.data(), bytes, capacity, tag);
    if (std::getenv("FLINT_MOCK_CORRUPT"))
      arena.fpga[flint::decodeRegion(p + 12).word()] ^= 1;
    return {};
  }
};
} // namespace xrt
