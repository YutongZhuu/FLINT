// Small, deterministic FLNT launches for native and Vitis C/RTL simulation.
// Each 260-pixel spatial row requires a second local batch with one word.
// 33 filters leave a partial group at every supported width.
#include "Npu.h"
#include <cstdio>

using namespace flint;

static int run(unsigned k, bool local) {
  constexpr unsigned c = 8, m = 33, h = 3, w = 260, plane = h * w;
  constexpr unsigned dst = c * plane;
  const unsigned n = local ? 3 : 1;
  const unsigned weights = c * m * k * k / 4;
  const unsigned constants = 5 + weights + m;
  const unsigned data = 16 + 16 * n;
  const unsigned addr = local ? Local : 0;
  const unsigned pad = k / 2;
  uint32_t raw[2048] = {
      Magic, 1, 32768, 32768, 1, n, constants * 4, 0,
      0, c, h, w, dst, m, h, w};
  unsigned pos = 16;
  if (local) {
    raw[pos] = Load;
    raw[pos + 2] = Local;
    raw[pos + 3] = c;
    raw[pos + 4] = h;
    raw[pos + 5] = w;
    pos += 16;
  }
  const uint32_t conv[] = {Conv, addr, addr + dst, c, h, w, 0, m, h, w, k, 1, pad, pad, 0, 0};
  for (unsigned i = 0; i < 16; ++i)
    raw[pos++] = conv[i];
  if (local) {
    raw[pos] = Store;
    raw[pos + 1] = Local + dst;
    raw[pos + 2] = dst;
    raw[pos + 3] = m;
    raw[pos + 4] = h;
    raw[pos + 5] = w;
  }
  // The sum over eight identical planes is exact after scaling by 1/8.
  raw[data + 4] = 0x3e000000;
  for (unsigned i = 0; i < weights; ++i)
    raw[data + 5 + i] = 0x01010101;
  for (unsigned i = 0; i < m; ++i)
    raw[data + 5 + weights + i] = i * c;

  ProgramBeat program[256] = {};
  uint32_t arena[8192] = {}, status[4] = {};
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
    pixels[i] = 1 + (i % plane) % 7 + local;
  flint_npu(program, arena, status, 4 * (data + constants), sizeof(arena), 0);
  if (status[0] || status[1] != n || status[2] || status[3] != FLINT_NPU_KIB * 1024) {
    std::printf("Bad status %u at command %u\n", status[0], status[1]);
    return 1;
  }
  for (unsigned i = 0; i < m * plane; ++i) {
    unsigned expected = i / plane;
    for (unsigned dy = 0; dy < k; ++dy) {
      for (unsigned dx = 0; dx < k; ++dx) {
        unsigned y = (i % plane) / w + dy - pad, x = i % w + dx - pad;
        if (y < h && x < w)
          expected += 1 + (y * w + x) % 7 + local;
      }
    }
    if (pixels[dst + i] != expected) {
      std::printf("Mismatch k=%u local=%d byte=%u expected=%u actual=%u\n",
          k, local, i, expected, (unsigned)pixels[dst + i]);
      return 1;
    }
  }
  return 0;
}

int main() {
  return run(1, false) || run(3, false) || run(1, true) || run(3, true);
}
