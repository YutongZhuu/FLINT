#ifndef FLINT_NPU_VECTORS_H
#define FLINT_NPU_VECTORS_H

#include "Npu.h"
#include "ProgramBlock.h"

namespace flint {
// Separate read, compute and write bursts let a single SRAM port serve
// the MAC, the vector unit and DMA. All paths move four INT8 lanes per word.
constexpr unsigned Burst = 128;
constexpr uint32_t Pad = 0x80808080U;

static inline uint32_t readWord(const uint32_t *ddr, const uint32_t *sram,
    bool local, uint32_t index) {
#pragma HLS INLINE
  if (local)
    return sram[index];
#ifdef FLINT_MAC_TEST_IO
  ++mac_words[0];
#endif
  return ddr[index];
}

static inline void writeWord(uint32_t *ddr, uint32_t *sram, bool local,
    uint32_t index, uint32_t value) {
#pragma HLS INLINE
  if (local) {
    sram[index] = value;
  } else {
    ddr[index] = value;
#ifdef FLINT_MAC_TEST_IO
    ++mac_words[3];
#endif
  }
}

// Select the bank outside each contiguous loop so the DDR path exposes
// unconditional, unit-stride accesses to the AXI burst inference pass.
static inline void gatherChunk(const uint32_t *arena, const uint32_t *sram,
    bool local, uint32_t start, uint32_t *chunk, unsigned count) {
#pragma HLS INLINE
  if (local) {
  GatherLocal:
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
      chunk[i] = sram[start + i];
    }
  } else {
  GatherDDR:
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
      chunk[i] = readWord(arena, sram, false, start + i);
    }
  }
}

static inline void scatterChunk(uint32_t *arena, uint32_t *sram, bool local,
    uint32_t start, const uint32_t *chunk, unsigned count) {
#pragma HLS INLINE
  if (local) {
  ScatterLocal:
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
      sram[start + i] = chunk[i];
    }
  } else {
  ScatterDDR:
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
      writeWord(arena, sram, false, start + i, chunk[i]);
    }
  }
}

static void transfer(const Command &cmd, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const Region x = cmd.input(), y = cmd.output();
  const bool flat = (!cmd.pitch || cmd.pitch == x.plane()) &&
      (!cmd.dstPitch() || cmd.dstPitch() == x.plane());
  const uint32_t words = (flat ? x.size() : x.plane()) / 4;
  uint32_t src = x.word(), dst = y.word();
  uint32_t tmp[Burst];
Planes:
  for (uint32_t c = 0; c < (flat ? 1 : cmd.c); ++c) {
  Chunks:
    for (uint32_t start = 0; start < words; start += Burst) {
      const unsigned count = words - start < Burst ? words - start : Burst;
      gatherChunk(arena, sram, x.local(), src + start, tmp, count);
      scatterChunk(arena, sram, y.local(), dst + start, tmp, count);
    }
    src += cmd.pitch ? cmd.pitch / 4 : words;
    dst += cmd.dstPitch() ? cmd.dstPitch() / 4 : words;
  }
}

static inline int8_t lane(uint32_t value, int i) {
#pragma HLS INLINE
  return (int8_t)(value >> (i * 8));
}

static inline uint32_t magnitude(int32_t x) {
#pragma HLS INLINE
  return x < 0 ? 0U - (uint32_t)x : (uint32_t)x;
}

// MAP stores four byte entries per word. ADD stores one signed bias
// per word. Replicate once per lane to serve four unrelated indices.
static Error lookup(const Command &cmd, const ProgramBeat *program, uint32_t params, int local,
    uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const bool add = cmd.op == Add;
  const Region x = cmd.input(), b = cmd.second(), y = cmd.output();
  const uint32_t words = x.size() / 4;
  ProgramBlock<258> entries;
  entries.load(program, params, add ? 258 : 64, local, 2);
  const int32_t mul = add ? (int32_t)entries.parameter(sram, 0) : 0;
  const uint32_t shift = add ? entries.parameter(sram, 1) : 0;
  if (shift > 23 || magnitude(mul) >= (1U << 24))
    return BadParameters;
  const uint32_t bound = 0x7fffffffU - (magnitude(mul) << 7);
  uint32_t table[4][256];
#pragma HLS ARRAY_PARTITION variable=table complete dim=1
#pragma HLS BIND_STORAGE variable=table type=ram_1p impl=lutram
  bool invalid = false;
LoadTable:
  for (unsigned i = 0; i < (add ? 256U : 64U); ++i) {
#pragma HLS PIPELINE II=1
    const uint32_t value = entries.parameter(sram, (add ? 2 : 0) + i);
    if (add && magnitude((int32_t)value) > bound)
      invalid = true;
    for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
      table[p][i] = value;
    }
  }
  if (invalid)
    return BadParameters;

  uint32_t left[Burst], right[Burst], result[Burst];
Vectors:
  for (uint32_t start = 0; start < words; start += Burst) {
    const unsigned count = words - start < Burst ? words - start : Burst;
    gatherChunk(arena, sram, x.local(), x.word() + start, left, count);
    if (add)
      gatherChunk(arena, sram, b.local(), b.word() + start, right, count);
  Apply:
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
      const uint32_t a = left[i], codes = add ? right[i] : a;
      uint32_t packed = 0;
      for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
        const uint8_t code = (uint8_t)(lane(codes, p) + 128);
        const uint32_t entry = table[p][add ? code : code >> 2];
        int32_t value;
        if (add) {
          const int32_t sum = lane(a, p) * mul + (int32_t)entry;
          const int32_t shifted = sum >> (shift & 31);
          value = shifted < -128 ? -128 : shifted > 127 ? 127 : shifted;
        } else {
          value = lane(entry, code & 3);
        }
        packed |= (uint32_t)(uint8_t)value << (8 * p);
      }
      result[i] = packed;
    }
    scatterChunk(arena, sram, y.local(), y.word() + start, result, count);
  }
  return Success;
}

static inline uint32_t horizontal(uint32_t prev, uint32_t mid, uint32_t next) {
#pragma HLS INLINE
  // Two neighboring bytes on each side of the four center pixels.
  const uint64_t span = (prev >> 16) | ((uint64_t)mid << 16) | ((uint64_t)next << 48);
  uint32_t result = 0;
  for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
    int8_t best = -128;
    for (int col = 0; col < 5; ++col) {
#pragma HLS UNROLL
      const int8_t v = (int8_t)(span >> (8 * (p + col)));
      best = v > best ? v : best;
    }
    result |= (uint32_t)(uint8_t)best << (8 * p);
  }
  return result;
}

// A separable 5x5 maximum uses one input read per word. The padded rows
// flush the window between channels without clearing the full line store.
static void maxPool(const Command &cmd, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const Region x = cmd.input(), y = cmd.output();
  const unsigned width = cmd.w / 4;
  uint32_t rows[5][MaxWidth / 4];
#pragma HLS ARRAY_PARTITION variable=rows complete dim=1
  uint32_t src = x.word(), dst = y.word();
  for (unsigned c = 0; c < cmd.c; ++c) {
    unsigned slot = 0;
    for (unsigned r = 0; r < cmd.h + 4; ++r) {
      uint32_t prev = Pad, mid = Pad;
    Horizontal:
      for (unsigned i = 0; i <= width; ++i) {
#pragma HLS PIPELINE II=1
        uint32_t next = Pad;
        if (r >= 2 && r < cmd.h + 2 && i < width)
          next = readWord(arena, sram, x.local(), src++);
        if (i)
          rows[slot][i - 1] = horizontal(prev, mid, next);
        prev = mid;
        mid = next;
      }
      slot = slot == 4 ? 0 : slot + 1;
      if (r < 4)
        continue;
    Vertical:
      for (unsigned i = 0; i < width; ++i) {
#pragma HLS PIPELINE II=1
        uint32_t packed = 0;
        for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
          int8_t best = -128;
          for (int row = 0; row < 5; ++row) {
#pragma HLS UNROLL
            const int8_t v = lane(rows[row][i], p);
            best = v > best ? v : best;
          }
          packed |= (uint32_t)(uint8_t)best << (8 * p);
        }
        writeWord(arena, sram, y.local(), dst++, packed);
      }
    }
  }
}

static void resize(const Command &cmd, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const Region x = cmd.input(), y = cmd.output();
  uint64_t row[MaxWidth / 4];
  uint32_t src = x.word(), dst = y.word();
  for (unsigned r = 0; r < cmd.c * cmd.h; ++r) {
  DoubleColumns:
    for (unsigned i = 0; i < cmd.w / 4; ++i) {
#pragma HLS PIPELINE II=1
      const uint32_t packed = readWord(arena, sram, x.local(), src++);
      uint64_t expanded = 0;
      for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
        const uint64_t v = (uint8_t)lane(packed, p);
        expanded |= (v | (v << 8)) << (16 * p);
      }
      row[i] = expanded;
    }
    for (int copy = 0; copy < 2; ++copy) {
    DoubleRows:
      for (unsigned i = 0; i < cmd.w / 2; ++i) {
#pragma HLS PIPELINE II=1
        const uint32_t v = (uint32_t)(row[i / 2] >> (32 * (i & 1)));
        writeWord(arena, sram, y.local(), dst++, v);
      }
    }
  }
}
} // namespace flint
#endif
