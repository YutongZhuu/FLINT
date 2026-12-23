#pragma once
#include "Int8Requantize.h"
#include "Npu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace flint {
// Direct, single-threaded convolution. One accumulator per output pixel,
// original CHW inputs and OIHW weights, no packing or matrix library.
inline void cpuConv(const Header &h, const Command &op, const uint32_t *params,
                    const int8_t *src, int8_t *dst) {
  const int xz = int32_t(params[0]), wz = int32_t(params[1]), yz = int32_t(params[2]);
  const unsigned count = op.m * op.c * op.k * op.k;
  if (xz < -128 || xz > 127 || wz < -128 || wz > 127 || yz < -128 || yz > 127 ||
      params[3] > 1 || !flint_int8::isPositiveNormalMultiplier(params[4]) ||
      !op.parametersFit(h, 20 + count + 4 * op.m + 256 * params[3]))
    throw std::runtime_error("invalid CPU convolution parameters");
  float multiplier;
  std::memcpy(&multiplier, params + 4, sizeof(multiplier));
  const auto *weights = reinterpret_cast<const int8_t *>(params + 5);
  const auto *bias = params + 5 + count / 4;
  const auto *lut = reinterpret_cast<const int8_t *>(bias + op.m);
  const unsigned inputPlane = op.pitch ? op.pitch : op.h * op.w;
  const unsigned outputPlane = op.dstPitch() ? op.dstPitch() : op.oh * op.ow;
  for (unsigned m = 0; m < op.m; ++m)
    for (unsigned y = 0; y < op.oh; ++y)
      for (unsigned x = 0; x < op.ow; ++x) {
        int32_t sum = 0;
        for (unsigned dy = 0; dy < op.k; ++dy)
          for (unsigned dx = 0; dx < op.k; ++dx) {
            const unsigned iy = y * op.stride + dy - op.top;
            const unsigned ix = x * op.stride + dx - op.left;
            if (iy >= op.h || ix >= op.w) continue;
            for (unsigned c = 0; c < op.c; ++c) {
              const int a = src[c * inputPlane + iy * op.w + ix] - xz;
              const int b = weights[((m * op.c + c) * op.k + dy) * op.k + dx] - wz;
              sum += a * b;
            }
          }
        const float scaled = float(int64_t(sum) + int32_t(bias[m])) * multiplier;
        const int q = int(std::clamp(std::nearbyint(scaled), float(-128 - yz), float(127 - yz))) + yz;
        dst[m * outputPlane + y * op.ow + x] = params[3] ? lut[q + 128] : q;
      }
}

// The caller preflights the same program for both paths. Both memory
// regions here are ordinary CPU memory, independent of the XRT buffers.
inline void runCpu(const uint32_t *program, int8_t *arena) {
  const auto h = decodeHeader(program);
  auto buffer = [&](Region r) { return arena + (r.local() ? h.ddr : 0) + r.offset(); };
  for (unsigned pc = 0; pc < h.commands; ++pc) {
    const auto op = decodeCommand(program + h.code() + 16 * pc);
    const auto *p = program + h.data() + op.params / 4;
    const auto *src = buffer(op.input());
    auto *dst = buffer(op.output());
    const unsigned plane = op.input().plane();
    switch (op.op) {
    case Conv:
      cpuConv(h, op, p, src, dst);
      break;
    case Load: case Store: case Copy:
      for (unsigned c = 0; c < op.c; ++c)
        std::memcpy(dst + c * (op.dstPitch() ? op.dstPitch() : plane),
                    src + c * (op.pitch ? op.pitch : plane), plane);
      break;
    case Map:
      for (unsigned i = 0; i < op.c * plane; ++i)
        dst[i] = reinterpret_cast<const int8_t *>(p)[src[i] + 128];
      break;
    case Add: {
      const auto *other = buffer(op.second());
      // Bound every signed 32-bit sum, including the -128 input.
      const int64_t mul = int32_t(p[0]);
      const int64_t bound = INT32_MAX - 128 * std::abs(mul);
      if (p[1] > 23 || bound < 0 || std::any_of(p + 2, p + 258, [bound](uint32_t entry) {
            return std::abs(int64_t(int32_t(entry))) > bound;
          }))
        throw std::runtime_error("invalid CPU addition parameters");
      for (unsigned i = 0; i < op.c * plane; ++i) {
        const int64_t sum = src[i] * mul + int32_t(p[2 + other[i] + 128]);
        dst[i] = std::clamp<int64_t>(sum >> p[1], -128, 127);
      }
      break;
    }
    case Resize:
      for (unsigned y = 0; y < op.c * op.h * 2; ++y)
        for (unsigned x = 0; x < op.w * 2; ++x)
          dst[y * op.w * 2 + x] = src[y / 2 * op.w + x / 2];
      break;
    case MaxPool:
      for (unsigned c = 0; c < op.c; ++c)
        for (unsigned y = 0; y < op.h; ++y)
          for (unsigned x = 0; x < op.w; ++x) {
            int8_t best = -128;
            for (unsigned r = y > 2 ? y - 2 : 0; r < std::min(op.h, y + 3); ++r)
              for (unsigned s = x > 2 ? x - 2 : 0; s < std::min(op.w, x + 3); ++s)
                best = std::max(best, src[c * plane + r * op.w + s]);
            dst[c * plane + y * op.w + x] = best;
          }
      break;
    default:
      throw std::runtime_error("unsupported CPU opcode");
    }
  }
}
} // namespace flint
