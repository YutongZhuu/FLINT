// Self-checking launches for native C++ and Vitis C/RTL simulation.
// The C driver can run ahead. Use the RTL transaction count for progress.
#include "Npu.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace flint;

struct Case {
  const char *name;
  unsigned c, m, h, w, k, stride, pad, oh, ow;
  bool local;
};

// Keep the original four transactions in order for comparison with a36b22a.
static const Case full[] = {
    {"original", 8, 33, 3, 260, 1, 1, 0, 3, 260, false},
    {"spatial", 8, 33, 3, 260, 3, 1, 1, 3, 260, false},
    {"local-point", 8, 33, 3, 260, 1, 1, 0, 3, 260, true},
    {"local-spatial", 8, 33, 3, 260, 3, 1, 1, 3, 260, true},
};

// At width 16, results spans three groups. Codes fills all four stripes
// in a DDR batch. The stem cases reuse a loaded row across two batches.
static const Case diagnose[] = {
    {"copy", 1, 1, 1, 4, 0, 0, 0, 1, 4, false},
    {"minimal", 8, 16, 1, 16, 1, 1, 0, 1, 16, false},
    {"partial", 8, 33, 1, 16, 1, 1, 0, 1, 16, false},
    {"results", 8, 33, 1, 64, 1, 1, 0, 1, 64, false},
    {"codes", 8, 33, 1, 256, 1, 1, 0, 1, 256, false},
    {"local", 8, 16, 1, 16, 1, 1, 0, 1, 16, true},
    {"stem-ddr", 3, 16, 4, 640, 6, 2, 2, 1, 320, false},
    {"stem-sram", 3, 16, 4, 640, 6, 2, 2, 1, 320, true},
    {"compact", 8, 255, 1, 72, 1, 1, 0, 1, 72, false},
    full[0],
};

static unsigned pixel(const Case &t, unsigned index) {
  if (t.k == 6)
    return 1;
  return 1 + index % 7 + (t.local && t.m == 33);
}

static int run(const Case &t) {
  const unsigned n = t.local ? 3 : 1;
  const unsigned addr = t.local ? Local : 0;
  const unsigned dst = t.c * t.h * t.w;
  const unsigned outputs = t.m * t.oh * t.ow;
  const unsigned weights = t.c * t.m * t.k * t.k / 4;
  const unsigned constants = t.k ? 5 + weights + t.m : 0;
  const unsigned data = 16 + 16 * n;
  uint32_t raw[2048] = {
      Magic, 1, 32768, 32768, 1, n, constants * 4, 0,
      0, t.c, t.h, t.w, dst, t.m, t.oh, t.ow};
  ProgramBeat program[256] = {};
  uint32_t arena[8192] = {}, status[4] = {};
  if (data + constants > 2048 || dst + outputs > sizeof(arena))
    return 1;

  const uint32_t load[16] = {Load, 0, addr, t.c, t.h, t.w};
  const uint32_t store[16] = {Store, addr + dst, dst, t.m, t.oh, t.ow};
  const uint32_t copy[16] = {Copy, 0, dst, t.c, t.h, t.w};
  const uint32_t conv[16] = {Conv, addr, addr + dst, t.c, t.h, t.w, 0, t.m, t.oh, t.ow,
                             t.k, t.stride, t.pad, t.pad};
  for (unsigned i = 0; i < 16; ++i) {
    if (t.local) {
      raw[16 + i] = load[i];
      raw[48 + i] = store[i];
    }
    raw[(t.local ? 32 : 16) + i] = t.k ? conv[i] : copy[i];
  }
  const bool compact = !std::strcmp(t.name, "compact");
  if (compact) {
    raw[16] = Detect;
    raw[22] = 128 + 10;
  }
  // Unit weights. Eight identical input planes scale exactly by 1/8.
  // The cropped stem has three planes of ones and uses unit scale.
  if (t.k) {
    raw[data + 4] = t.k == 6 ? 0x3f800000 : 0x3e000000;
    for (unsigned i = 0; i < weights; ++i)
      raw[data + 5 + i] = 0x01010101;
    for (unsigned i = 0; i < t.m; ++i)
      raw[data + 5 + weights + i] = i * (t.k == 6 ? 1 : t.c);
  }

  for (unsigned i = 0; i < data + constants; ++i) {
#ifdef FLINT_VITIS_COSIM
    const unsigned lo = (i % ProgramLanes) * 32;
    program[i / ProgramLanes].range(lo + 31, lo) = raw[i];
#else
    program[i / ProgramLanes].words[i % ProgramLanes] = raw[i];
#endif
  }
  auto pixels = reinterpret_cast<unsigned char *>(arena);
  for (unsigned i = 0; i < dst; ++i)
    pixels[i] = pixel(t, i % (t.h * t.w));

  std::printf("FLINT_CSIM case=%s commands=%u output_words=%u\n", t.name, n, compact ? 493 : outputs / 4);
  std::fflush(stdout);
  flint_npu(program, arena, status, 4 * (data + constants), sizeof(arena), 0);
  if (status[0] || status[1] != n || status[2] || status[3] != FLINT_NPU_KIB * 1024) {
    std::printf("Bad status %u at command %u\n", status[0], status[1]);
    return 1;
  }
  if (compact) {
    // Two batches, including a short tail. Saturated classes tie at
    // 127, so the earliest saturated class wins.
    auto *out = arena + dst / 4;
    if (out[0] != 164) return 1;
    unsigned j = 1;
    for (unsigned start : {0U, 64U})
      for (unsigned a = 0; a < 3; ++a)
        for (unsigned i = start; i < std::min(start + 64, t.ow); ++i) {
          auto value = [&](unsigned c) { return std::min(127U, a * 85 + c + pixel(t, i)); };
          if (value(4) < 10) continue;
          unsigned label = 0;
          while (value(5 + label) < value(84)) ++label;
          unsigned first = a * t.ow + i + (label << 16) + (value(4) << 24);
          unsigned coords = value(0) + (value(1) << 8) + (value(2) << 16) + (value(3) << 24);
          if (out[j++] != first || out[j++] != coords || out[j++] != value(84)) return 1;
        }
    return j != 493 || out[j] != 0;
  }
  for (unsigned i = 0; i < outputs; ++i) {
    const unsigned pos = i % (t.oh * t.ow);
    unsigned expected = t.k ? i / (t.oh * t.ow) : pixel(t, pos);
    for (unsigned dy = 0; dy < t.k; ++dy) {
      for (unsigned dx = 0; dx < t.k; ++dx) {
        const unsigned y = pos / t.ow * t.stride + dy - t.pad;
        const unsigned x = pos % t.ow * t.stride + dx - t.pad;
        if (y < t.h && x < t.w)
          expected += pixel(t, y * t.w + x) * (t.k == 6 ? t.c : 1);
      }
    }
    if (pixels[dst + i] != expected) {
      std::printf("Mismatch case=%s byte=%u expected=%u actual=%u\n",
          t.name, i, expected, (unsigned)pixels[dst + i]);
      return 1;
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  const char *name = argc == 1 ? "full" : argv[1];
  if (argc > 2)
    return 2;
  if (!std::strcmp(name, "full")) {
    for (const Case &t : full)
      if (run(t)) return 1;
    return 0;
  }
  const bool all = !std::strcmp(name, "diagnose");
  for (const Case &t : diagnose) {
    if (all || !std::strcmp(name, t.name)) {
      if (run(t)) return 1;
      if (!all) return 0;
    }
  }
  return all ? 0 : 2;
}
