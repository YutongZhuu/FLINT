// One program upload per process, one invocation per frame on each active CU.
#include "Cpu.h"
#include "Replay.h"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace flint;
using Words = std::vector<uint32_t>;
using Clock = std::chrono::steady_clock;
constexpr uint32_t MaxBytes = 256U << 20;
#ifdef FLINT_MOCK_XRT
constexpr bool Simulation = true;
#else
constexpr bool Simulation = false;
#endif
constexpr const char *Engine = Simulation ? "simulation" : "fpga";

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
    const Error error = cmd.op == Detect ? BadOpcode : cmd.validate(h);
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

// A compact result can replace only the final write to a head. Scan
// backwards because earlier layers can reuse these DDR addresses.
void compactHeads(Words &program, const Plan &plan, const Detector &detector) {
  for (unsigned j = 0; j < plan.outputs.size(); ++j) {
    const Region out = plan.outputs[j];
    bool found = false;
    for (unsigned pc = plan.header.commands; pc-- > 0;) {
      auto *raw = program.data() + plan.header.code() + 16 * pc;
      const auto cmd = decodeCommand(raw);
      require(!cmd.input().overlaps(out, cmd.pitch) &&
          (cmd.op != Add || !cmd.second().overlaps(out)), "detection head has another reader");
      const auto dst = cmd.output();
      if (!dst.overlaps(out, cmd.dstPitch()))
        continue;
      require(cmd.op == Conv && cmd.k == 1 && dst.address == out.address &&
          dst.c == out.c && dst.h == out.h && dst.w == out.w,
          "expected a terminal detection convolution");
      raw[0] = Detect;
      raw[6] = detector.cutoff(j);
      require(decodeCommand(raw).validate(plan.header) == Success, "invalid compact head");
      found = true;
      break;
    }
    require(found, "missing detection head");
  }
}

struct Worker {
  xrt::kernel kernel;
  xrt::bo arena, status;
  Words heads;
  uint32_t info[4] = {};
  unsigned launches = 0;
  Worker(xrt::device &device, const xrt::uuid &uuid, unsigned id, const Plan &plan, size_t headBytes)
      : kernel(device, uuid, "flint_npu:{flint_npu_" + std::to_string(id) + "}"),
        arena(device, plan.header.ddr, kernel.group_id(1)), status(device, sizeof(info), kernel.group_id(2)),
        heads(headBytes / 4) {}

  void report(unsigned id, const char *phase) const {
    std::fprintf(stderr, "FLINT_CU cu=%u phase=%s status=%u pc=%u pinned_load_bytes=%u "
        "capacity_bytes=%u\n", id, phase, info[0], info[1], info[2], info[3]);
  }

  size_t collect(const Plan &plan, unsigned id, uint32_t capacity, bool compact) {
    status.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sizeof(info), 0);
    status.read(info, sizeof(info), 0);
    const bool cold = launches == 0;
    const bool valid = info[0] == Success && info[1] == plan.header.commands &&
        info[2] == (cold ? plan.header.pinned : 0) && info[3] == capacity;
    if (!valid)
      report(id, cold ? "cold" : "warm");
    require(valid, "unexpected NPU status");
    ++launches;
    size_t start = 0;
    const auto *mapped = compact ? arena.map<int8_t *>() : nullptr;
    for (const Region &out : plan.outputs) {
      if (compact) {
        arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE, 4, out.offset());
        const auto bytes = CandidateBytes * Detector::candidateCount(mapped + out.offset(), out.plane());
        if (bytes)
          arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, out.offset() + 4);
        start += 4 + bytes;
        continue;
      }
      arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE, out.size(), out.offset());
      if (!heads.empty())
        arena.read(heads.data() + start / 4, out.size(), out.offset());
      start += out.size();
    }
    return start;
  }
};

struct Options {
  bool probe, benchmark;
  unsigned warmup, runs, workers;
  unsigned sources = 0, period = 0;
  bool compact = false, compare = false;
  bool video = false;
  bool camera = false;
};

template<class Infer>
void compare(const Options &options, const Detector &detector, const char *input, const Plan &plan,
             const Words &program, int8_t *device, Infer infer) {
  using Ms = std::chrono::duration<double, std::milli>;
  struct Times { double prepare = 0, inference = 0, post = 0; } times[2];
  std::vector<int8_t> cpu(plan.header.ddr + plan.header.available());
  std::vector<Detection> boxes[2];
  for (unsigned i = 0; i < options.warmup + options.runs; ++i) {
    // Alternate first use of the same PPM. Neither path overlaps frames.
    for (unsigned turn = 0; turn < 2; ++turn) {
      const unsigned id = (turn + i) % 2;
      auto *arena = id ? device : cpu.data();
      const auto start = Clock::now();
      auto image = detector.prepare(input, arena);
      const auto ready = Clock::now();
      if (id) infer();
      else runCpu(program.data(), arena);
      const auto done = Clock::now();
      boxes[id] = detector.decode(image, arena);
      const auto end = Clock::now();
      if (i >= options.warmup) {
        times[id].prepare += Ms(ready - start).count();
        times[id].inference += Ms(done - ready).count();
        times[id].post += Ms(end - done).count();
      }
    }
    // Read the already synchronized buffer outside both timers.
    for (const auto &out : plan.outputs)
      require(!std::memcmp(cpu.data() + out.offset(), device + out.offset(), out.size()),
              "CPU output mismatch at pair " + std::to_string(i));
    require(boxes[0] == boxes[1], "CPU detection mismatch at pair " + std::to_string(i));
  }
  auto report = [&](const char *name, Times t) {
    const double total = t.prepare + t.inference + t.post;
    const auto n = options.runs;
    std::fprintf(stderr, "FLINT_COMPARE engine=%s runs=%u warmup=%u prepare_ms=%.6f "
        "inference_ms=%.6f post_ms=%.6f frame_ms=%.6f fps=%.6f\n", name, n, options.warmup,
        t.prepare / n, t.inference / n, t.post / n, total / n, 1000 * n / total);
    return total;
  };
  const auto baseline = report("cpu", times[0]);
  const auto accelerated = report(Engine, times[1]);
  if (!Simulation)
    std::fprintf(stderr, "FLINT_SPEEDUP scope=rgb_to_boxes ratio=%.4f\n", baseline / accelerated);
  std::fprintf(stderr, "FLINT_VERIFY stage=compare status=pass pairs=%u\n", options.runs + options.warmup);
  detector.report(boxes[1]);
}

unsigned number(const char *value, unsigned min, unsigned max) {
  const std::string text(value);
  require(!text.empty() && text.size() <= 6 &&
      text.find_first_not_of("0123456789") == std::string::npos, "expected a decimal count");
  const auto n = std::stoul(text);
  require(n >= min && n <= max, "count out of range");
  return static_cast<unsigned>(n);
}

void execute(const char *xclbin, Words program, const char *input,
    uint32_t capacity, const Options &options, const char *tables) {
  const unsigned count = options.workers;
  const auto plan = preflight(program, capacity);
  const uint32_t bytes = program.size() * 4, size = plan.input.size();
  Words images;
  std::optional<Detector> detector;
  if (tables) {
    detector.emplace(tables, plan.input, plan.outputs, options.compact);
    if (options.compact)
      compactHeads(program, plan, *detector);
  } else {
    images = load(input);
    require(images.size() * 4 == (options.probe ? 2ULL : 1ULL) * size, "incorrect input length");
  }
  xrt::device device(0);
  const auto uuid = device.load_xclbin(xclbin);
  std::vector<Worker> units;
  units.reserve(count);
  size_t headBytes = 0;
  for (auto &out : plan.outputs)
    headBytes += out.size();
  for (unsigned i = 0; i < count; ++i)
    units.emplace_back(device, uuid, i + 1, plan, detector ? 0 : headBytes);
  const auto group = units.front().kernel.group_id(0);
  for (auto &unit : units)
    require(unit.kernel.group_id(0) == group, "CUs need shared program memory");
  // A final partial beat must be backed by the BO. Keep the unpadded
  // length for validation and the kernel's program_bytes argument.
  program.resize((program.size() + ProgramLanes - 1) / ProgramLanes * ProgramLanes);
  const size_t uploadBytes = program.size() * sizeof(uint32_t);
  xrt::bo code(device, uploadBytes, group);
  code.write(program.data(), uploadBytes, 0);
  code.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::fprintf(stderr, "FLINT_PROGRAM program_bytes=%u commands=%u cus=%u upload_bytes=%zu\n",
      bytes, plan.header.commands, count, uploadBytes);
  std::fprintf(stderr, "FLINT_IO input_bytes=%u %s=%zu status_bytes=%zu\n",
      size, options.compact ? "head_capacity" : "head_bytes", headBytes, sizeof(units.front().info));

  Words results[2];
  const uint64_t tag = (uint64_t(Clock::now().time_since_epoch().count()) & ~Reload) | 1;
  // A batch submits all active CUs before waiting. Its latency includes
  // both directions of BO synchronization, including the status record.
  auto batch = [&](unsigned active, unsigned round, const char *phase = nullptr) {
    const auto start = Clock::now();
    std::vector<xrt::run> runs;
    runs.reserve(active);
    for (unsigned i = 0; i < active; ++i) {
      if (!detector) {
        const unsigned frame = options.probe ? i ^ round : 0;
        units[i].arena.write(images.data() + frame * (size / 4), size, plan.input.offset());
      }
      units[i].arena.sync(XCL_BO_SYNC_BO_TO_DEVICE, size, plan.input.offset());
    }
    unsigned completed = 0;
    try {
      for (unsigned i = 0; i < active; ++i) {
        auto &unit = units[i];
        runs.emplace_back(unit.kernel(code, unit.arena, unit.status, bytes,
            plan.header.ddr, unit.launches ? tag : tag | Reload));
      }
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
    size_t received = 0;
    for (unsigned i = 0; i < active; ++i)
      received += units[i].collect(plan, i + 1, capacity, options.compact);
    const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (options.compact)
      std::fprintf(stderr, "FLINT_COMPACT candidates=%zu head_bytes=%zu\n",
          (received - plan.outputs.size() * 4) / CandidateBytes, received);
    for (unsigned i = 0; !detector && i < active; ++i) {
      auto &saved = results[options.probe ? i ^ round : 0];
      if (saved.empty())
        saved = units[i].heads;
      else
        require(saved == units[i].heads, "inconsistent heads for the same frame");
    }
    if (phase) {
      for (unsigned i = 0; i < active; ++i)
        units[i].report(i + 1, phase);
      std::fprintf(stderr, "FLINT_BATCH phase=%s frames=%u batch_ms=%.3f\n", phase, active, ms);
    }
    return ms;
  };

  if (options.compare) {
    compare(options, *detector, input, plan, program,
        units.front().arena.map<int8_t *>(), [&] { batch(1, 0); });
    return;
  }
  if (options.sources) {
    auto &unit = units.front();
    xrt::bo spare(device, plan.header.ddr, unit.kernel.group_id(1));
    auto *current = unit.arena.map<int8_t *>();
    std::vector<int8_t> cpu;
    if (options.video) {
      cpu.resize(plan.header.ddr + plan.header.available());
      std::fprintf(stderr, "FLINT_VIDEO engine=%s\n", Engine);
    }
    replay(*detector, input, options.sources, options.runs, options.period,
        current, spare.map<int8_t *>(), [&](int8_t *arena) {
          if (options.video && arena == cpu.data()) return runCpu(program.data(), arena);
          if (current != arena) {
            std::swap(unit.arena, spare);
            current = arena;
          }
          batch(1, 0, unit.launches ? nullptr : "cold");
        }, options.video ? cpu.data() : nullptr);
    return;
  }
  if (options.camera) {
    auto *arena = units.front().arena.map<int8_t *>();
    // One PPM in, one counted response out. Never wait for the next frame to flush.
    while (std::cin.peek() != EOF) {
      auto image = detector->prepare(std::cin, arena);
      batch(1, 0);
      detector->report(detector->decode(image, arena), stdout);
      require(std::fflush(stdout) == 0, "failed to send camera detections");
    }
    require(std::cin.eof() && !std::cin.bad(), "failed to read camera input");
    return;
  }
  if (detector) {
    const auto start = Clock::now();
    auto *arena = units.front().arena.map<int8_t *>();
    auto image = detector->prepare(input, arena);
    const auto ready = Clock::now();
    const double batchMs = batch(1, 0, "cold");
    const auto completed = Clock::now();
    auto boxes = detector->decode(image, arena);
    const auto done = Clock::now();
    using Ms = std::chrono::duration<double, std::milli>;
    std::fprintf(stderr, "FLINT_FRAME width=%d height=%d prepare_ms=%.3f batch_ms=%.3f "
        "decode_ms=%.3f total_ms=%.3f\n", image.width, image.height, Ms(ready - start).count(),
        batchMs, Ms(done - completed).count(), Ms(done - start).count());
    detector->report(boxes);
    return;
  }
  batch(count, 0, "cold");
  if (options.probe)
    batch(count, 1, "warm");
  if (options.benchmark) {
    for (unsigned i = 0; i < options.warmup; ++i)
      batch(count, 0);
    std::vector<double> samples;
    double total = 0;
    for (unsigned done = 0; done < options.runs;) {
      const unsigned active = std::min(count, options.runs - done);
      const auto elapsed = batch(active, 0);
      samples.push_back(elapsed);
      total += elapsed;
      done += active;
    }
    std::sort(samples.begin(), samples.end());
    auto percentile = [&](unsigned percent) {
      return samples[(samples.size() * percent + 99) / 100 - 1];
    };
    std::fprintf(stderr, "FLINT_BENCHMARK runs=%u warmup=%u inflight=%u batches=%zu "
        "total_ms=%.3f fps=%.3f batch_p50_ms=%.3f batch_p95_ms=%.3f\n",
        options.runs, options.warmup, count, samples.size(), total,
        1000.0 * options.runs / total, percentile(50), percentile(95));
  }
  std::ofstream out("heads.i8", std::ios::binary);
  for (unsigned i = 0; i < (options.probe ? 2U : 1U); ++i)
    out.write(reinterpret_cast<const char *>(results[i].data()), results[i].size() * 4);
  out.close();
  require(out.good(), "failed to write heads");
}
} // namespace

int main(int argc, char **argv) try {
  require(argc >= 7,
      "usage: npu_runner xclbin program input 256|512 1|2 run tables [--compact]|probe|"
      "compare tables warmup runs|benchmark warmup runs workers|stream tables sources runs period_ms [--compact]|"
      "video tables frames period_ms|camera tables (input -)");
  const std::string kib = argv[4], mode = argv[6];
  require(kib == "256" || kib == "512", "bad firmware SRAM capacity");
  const unsigned available = number(argv[5], 1, 2);
  Options options{mode == "probe", mode == "benchmark", 0, 1, mode == "probe" ? available : 1};
  options.compare = mode == "compare";
  options.video = mode == "video";
  options.camera = mode == "camera";
  if (((mode == "run" && argc == 9) || (mode == "stream" && argc == 12)) &&
      std::string(argv[argc - 1]) == "--compact") {
    options.compact = true;
    --argc;
  }
  require((options.benchmark && argc == 10) || (options.probe && argc == 7) ||
          ((options.compare || options.video) && argc == 10) ||
          ((mode == "run" || options.camera) && argc == 8) || (mode == "stream" && argc == 11),
          "bad runner mode or argument count");
  require(!options.camera || std::string(argv[3]) == "-", "camera expects - for stdin");
  if (options.compare) {
    options.warmup = number(argv[8], 0, 999999);
    options.runs = number(argv[9], 1, 999999);
  } else if (options.benchmark) {
    options.warmup = number(argv[7], 0, 999999);
    options.runs = number(argv[8], 1, 999999);
    options.workers = number(argv[9], 1, available);
    require(options.workers <= options.runs, "too few frames for requested concurrency");
  } else if (options.video) {
    options.sources = options.runs = number(argv[8], 2, 999999);
    options.period = number(argv[9], 1, 9999);
  } else if (mode == "stream") {
    options.sources = number(argv[8], 1, 999999);
    options.runs = number(argv[9], 1, 999999);
    options.period = number(argv[10], 0, 9999);
  }
  execute(argv[1], load(argv[2]), argv[3], kib == "256" ? 262144 : 524288,
          options, mode == "run" || options.camera || options.sources || options.compare ? argv[7] : nullptr);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "FLINT_ERROR stage=runner %s\n", e.what());
  return 1;
}
