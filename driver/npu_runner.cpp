// KV260 smoke test for one immutable FLNT program. Alternate two frames on
// each CU, compare across CUs, then return both sets of raw heads to the Mac.
#include "Npu.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace flint;
using Words = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
constexpr uint32_t MaxBytes = 256U << 20;

void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}

Words load(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamoff>(file.tellg());
  require(bytes > 0 && bytes <= MaxBytes && bytes % 4 == 0,
      std::string("missing or invalid file ") + path);
  Words data(bytes / 4);
  file.seekg(0);
  file.read(reinterpret_cast<char *>(data.data()), bytes);
  require(file.good(), std::string("short read from ") + path);
  return data;
}

struct Plan {
  Header header;
  Region input;
  std::vector<Region> outputs;
};

// Prove every read comes from this frame, including pitched DMA and aliased
// channel joins. SRAM from an earlier frame is never a valid activation.
Plan preflight(const Words &program, uint32_t capacity) {
  require(program.size() >= 8, "short header");
  const auto *words = program.data();
  const Header h = decodeHeader(words);
  require(h.valid(program.size() * 4, MaxBytes, capacity), "bad header or insufficient SRAM");
  const Region input = decodeRegion(words + 8);
  require(!input.local() && input.fits(h), "invalid input");
  std::vector<Region> outputs;
  for (unsigned i = 0; i < h.outputs; ++i) {
    const Region out = decodeRegion(words + 12 + 4 * i);
    require(!out.local() && out.fits(h) && !input.overlaps(out), "invalid output");
    for (const auto &prior : outputs)
      require(!prior.overlaps(out), "overlapping outputs");
    outputs.push_back(out);
  }

  std::vector<uint8_t> ready((h.ddr + h.available()) / 4);
  auto access = [&](Region r, uint32_t pitch, bool write, unsigned pc) {
    const uint32_t start = r.word() + (r.local() ? h.ddr / 4 : 0);
    const uint32_t step = (pitch ? pitch : r.plane()) / 4;
    for (unsigned c = 0; c < r.c; ++c) {
      auto first = ready.begin() + start + c * step, last = first + r.plane() / 4;
      if (write)
        std::fill(first, last, 1);
      else if (std::find(first, last, 0) != last)
        throw std::runtime_error("read before write at PC " + std::to_string(pc));
    }
  };
  access(input, 0, true, 0);
  for (unsigned pc = 0; pc < h.commands; ++pc) {
    const Command cmd = decodeCommand(words + h.code() + 16 * pc);
    const Error error = cmd.validate(h);
    require(error == Success, "invalid command at PC " + std::to_string(pc) +
        " error " + std::to_string(error));
    access(cmd.input(), cmd.pitch, false, pc);
    if (cmd.op == Add)
      access(cmd.second(), 0, false, pc);
    access(cmd.output(), cmd.dstPitch(), true, pc);
  }
  for (const auto &r : outputs)
    access(r, 0, false, h.commands);
  return {h, input, outputs};
}

struct Worker {
  xrt::kernel kernel;
  xrt::bo arena, status;
  Worker(xrt::device &device, const xrt::uuid &uuid, unsigned id, uint32_t bytes)
      : kernel(device, uuid, "flint_npu:{flint_npu_" + std::to_string(id) + "}"),
        arena(device, bytes, kernel.group_id(1)), status(device, 16, kernel.group_id(2)) {}

  Words collect(const Plan &plan, unsigned id, uint32_t capacity, bool cold) {
    uint32_t info[4];
    status.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sizeof(info), 0);
    status.read(info, sizeof(info), 0);
    std::fprintf(stderr, "CU %u %s status=%u pc=%u pinned_load=%u capacity=%u\n",
        id, cold ? "cold" : "warm", info[0], info[1], info[2], info[3]);
    require(info[0] == Success && info[1] == plan.header.commands &&
        info[2] == (cold ? plan.header.pinned : 0) && info[3] == capacity,
        "unexpected NPU status");
    Words heads;
    for (const Region &out : plan.outputs) {
      const auto start = heads.size();
      heads.resize(start + out.size() / 4);
      arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE, out.size(), out.offset());
      arena.read(heads.data() + start, out.size(), out.offset());
    }
    return heads;
  }
};

void execute(const char *xclbin, const Words &program, const Words &images,
    uint32_t capacity, unsigned count) {
  const auto plan = preflight(program, capacity);
  const uint32_t bytes = program.size() * 4, size = plan.input.size();
  require(images.size() * 4 == 2ULL * size, "expected two packed inputs");
  xrt::device device(0);
  const auto uuid = device.load_xclbin(xclbin);
  std::vector<Worker> units;
  units.reserve(count);
  for (unsigned i = 0; i < count; ++i)
    units.emplace_back(device, uuid, i + 1, plan.header.ddr);
  const auto group = units.front().kernel.group_id(0);
  for (auto &unit : units)
    require(unit.kernel.group_id(0) == group, "CUs need shared program memory");
  xrt::bo code(device, bytes, group);
  code.write(program.data(), bytes, 0);
  code.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::fprintf(stderr, "Program %u bytes uploaded once, %u CU(s), %u bytes in per frame\n",
      bytes, count, size);

  Words results[2];
  const uint64_t tag = (uint64_t(Clock::now().time_since_epoch().count()) & ~Reload) | 1;
  for (unsigned round = 0; round < 2; ++round) {
    std::vector<xrt::run> runs;
    runs.reserve(count);
    for (unsigned i = 0; i < count; ++i) {
      const auto *src = images.data() + (i ^ round) * (size / 4);
      units[i].arena.write(src, size, plan.input.offset());
      units[i].arena.sync(XCL_BO_SYNC_BO_TO_DEVICE, size, plan.input.offset());
    }
    const auto start = Clock::now();
    unsigned completed = 0;
    try {
      for (auto &unit : units)
        runs.emplace_back(unit.kernel(code, unit.arena, unit.status, bytes,
            plan.header.ddr, round ? tag : tag | Reload));
      for (auto &run : runs) {
        const auto state = run.wait(60000);
        require(state == ERT_CMD_STATE_COMPLETED, "XRT state " + std::to_string(int(state)));
        ++completed;
      }
    } catch (...) {
      // Keep all BOs alive while aborting outstanding commands.
      for (size_t i = completed; i < runs.size(); ++i)
        runs[i].abort();
      throw;
    }
    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::fprintf(stderr, "Submit through completion of %u frame(s) %.3f ms\n", count, ms);
    for (unsigned i = 0; i < count; ++i) {
      auto heads = units[i].collect(plan, i + 1, capacity, round == 0);
      auto &saved = results[i ^ round];
      if (saved.empty())
        saved = std::move(heads);
      else
        require(saved == heads, "CUs disagree on the same frame");
    }
  }
  std::ofstream out("heads.i8", std::ios::binary);
  for (const Words &heads : results)
    out.write(reinterpret_cast<const char *>(heads.data()), heads.size() * 4);
  out.close();
  require(out.good(), "failed to write heads");
  std::fprintf(stderr, "%zu bytes of heads + 16 bytes of status per frame\n", results[0].size() * 4);
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 6, "usage: npu_runner flint.xclbin program.flint images.i8 256|512 1|2");
  const std::string kib = argv[4], cus = argv[5];
  require((kib == "256" || kib == "512") && (cus == "1" || cus == "2"), "bad firmware metadata");
  execute(argv[1], load(argv[2]), load(argv[3]), kib == "256" ? 262144 : 524288, cus == "1" ? 1 : 2);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "NPU runner failed: %s\n", e.what());
  return 1;
}
