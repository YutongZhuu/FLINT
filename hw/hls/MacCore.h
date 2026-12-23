#ifndef FLINT_MAC_CORE_H
#define FLINT_MAC_CORE_H

#include <hls_stream.h>
#ifndef __SYNTHESIS__
#include <cassert>
#endif
#include "Npu.h"
#include "Int8Requantize.h"
#include "ProgramBlock.h"

#ifdef FLINT_MAC_TEST_IO
extern "C" uint64_t mac_iterations, mac_stripes, mac_bubbles;
extern "C" uint64_t mac_stages[5], mac_batches, mac_point_reads;
#define COUNT_STAGE(stage) (++mac_stages[stage])
#define COUNT_WORD(port) (++mac_words[port])
#else
#define COUNT_WORD(port) ((void)0)
#define COUNT_STAGE(stage) ((void)0)
#endif

#ifndef FLINT_MAC_CHANNELS
#define FLINT_MAC_CHANNELS 16
#endif

namespace {
constexpr int M = FLINT_MAC_CHANNELS; // parallel output channels
constexpr int P = 4; // adjacent pixels
constexpr int R = 4; // reduction lanes
constexpr int MaxWords = 16; // 64 pixels per stripe
// A full stripe spans at most 64*16, 128*8 or 256*4 packed output words.
constexpr int BatchStripes = 4;
constexpr int BatchWords = BatchStripes * 64 * MaxWords;
constexpr int Filters = 8; // filters per program transfer and result link
constexpr int Links = M / Filters;
constexpr int WeightBanks = M == 32 ? 16 : 8;
constexpr int WeightDepth = 32768 / WeightBanks;
static_assert(M == 8 || M == 16 || M == 32, "unsupported MAC width");
constexpr int BankReads = M / WeightBanks;
constexpr int AccumDepth = (64 / M) * MaxWords;
static_assert(M == WeightBanks || M == 2 * WeightBanks, "one or two reads per weight bank");
static_assert((256 / WeightBanks) * 128 <= WeightDepth, "large output block");
static_assert((128 / WeightBanks) * 256 <= WeightDepth, "medium output block");
static_assert((64 / WeightBanks) * (128 * 9 / R) <= WeightDepth, "deepest reduction");
static_assert(M * P * AccumDepth * sizeof(int32_t) == 16 * 1024, "accumulator capacity");
static_assert(FLINT_LINE_DEPTH * R * 2 >= 512 * 16, "pointwise read capacity");

#ifdef __SYNTHESIS__
using Operand = ap_int<9>;
#else
using Operand = int16_t;
#endif

static Operand center(uint32_t word, int lane, int zero) {
#pragma HLS INLINE
  return (Operand)((int8_t)(word >> (8 * lane)) - zero);
}

static int32_t product(Operand x, Operand w) {
#pragma HLS INLINE
  int32_t result;
#pragma HLS BIND_OP variable=result op=mul impl=dsp
  result = x * w;
  return result;
}

// Stage eight filters in the original OIHW order. macShape() bounds
// depth to 128 words for 1x1, 288 for 3x3 and 36 for the stem.
using FilterGroup = flint::ProgramBlock<Filters * (128 * 9 / R)>;

// One block of 36 OIHW bytes represents either four 3x3 channels or one
// 6x6 channel. Transpose once on load, matching the input window's R lanes.
static void packSpatial(const FilterGroup &src, const uint32_t *sram,
    uint32_t start, uint32_t weights[WeightBanks][WeightDepth],
    int lane, int base, bool stem) {
#pragma HLS INLINE
  uint32_t raw[9];
#pragma HLS ARRAY_PARTITION variable=raw complete
ReadWeights:
  for (int i = 0; i < 9; ++i) {
#pragma HLS PIPELINE II=1
    raw[i] = src.parameter(sram, start + i);
  }
PackWeights:
  for (int tap = 0; tap < 9; ++tap) {
#pragma HLS PIPELINE II=1
    uint32_t packed = 0;
    for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
      const int idx = stem ? (2 * (tap / 3) + r / 2) * 6 + 2 * (tap % 3) + r % 2
                           : r * 9 + tap;
      packed |= ((raw[idx / 4] >> (8 * (idx % 4))) & 255U) << (8 * r);
    }
    weights[lane][base + tap] = packed;
  }
}

// Each channel carries one word of four pixels. The result links are split
// into fixed groups of eight channels so each FIFO is at most 1024 bits wide.
struct Window { uint32_t data[R]; };
struct Result { int32_t data[Filters][P]; };
using WordStream = hls::stream<uint32_t>;
using Windows = hls::stream<Window>;
using Results = hls::stream<Result>;

// A batch is a contiguous part of one output row (one flat plane for 1x1).
// The loader and window generator share exactly the same input row bounds.
struct Batch {
  int c, h, w, k, left, stride;
  int rowWords, stripe, step, depth, active, groups;
  int x0, firstY, beginRow, endRow;
  bool screen, replay;
  int width(int x) const { return rowWords - x < stripe ? rowWords - x : stripe; }
};

// Visit each new spatial row once per output block. For pointwise layers
// read consecutive stripes of a channel in one contiguous run.
static void loadInputs(const uint32_t *arena, const uint32_t *sram,
    uint32_t src, bool local, Batch b, WordStream &inputs) {
#pragma HLS INLINE off
  const bool point = b.k == 1;
  const int plane = b.h * b.w / 4;
  const int step = b.step;
  const int begin = point ? b.x0 : b.beginRow * step;
  const int end = point ? b.x0 + b.rowWords : b.endRow * step;
  if (b.replay)
    return;
  for (int offset = begin; offset < end; offset += step) {
    const int count = end - offset < step ? end - offset : step;
    for (int ic = 0; ic < b.c; ++ic) {
      const uint32_t start = src + ic * plane + offset;
      if (local) {
      LoadLocal:
        for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
          inputs.write(sram[start + i]);
          COUNT_STAGE(0);
        }
      } else {
#ifdef FLINT_MAC_TEST_IO
        if (point) ++mac_point_reads;
#endif
      LoadWords:
        for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
          inputs.write(arena[start + i]);
          COUNT_STAGE(0);
          COUNT_WORD(0);
        }
      }
    }
  }
}

// Emit the first stripe as every fourth channel arrives. The spatial ring
// is idle for 1x1, so use its four banks for the remaining stripes.
static void pointWindows(WordStream &inputs, Windows &windows,
    uint64_t lines[R][FLINT_LINE_DEPTH], Batch b) {
#pragma HLS INLINE
  uint32_t held[R - 1][MaxWords];
#pragma HLS ARRAY_PARTITION variable=held complete dim=1
  const int pitch = b.step / 2;
  for (int x = 0; x < b.rowWords; x += b.step) {
    const int span = b.rowWords - x < b.step ? b.rowWords - x : b.step;
    int word = 0, lane = 0, base = 0;
    uint32_t low = 0;
  PointLoop:
    for (int i = 0; i < (b.replay ? 0 : span * b.c); ++i) {
#pragma HLS PIPELINE II=1
      const uint32_t value = inputs.read();
      // Retain the first stripe too when a second pass may need it.
      if (b.screen || word >= b.stripe) {
        if (!(word & 1)) low = value;
        if ((word & 1) || word + 1 == span)
          lines[lane][base + word / 2] = (word & 1) ? low | ((uint64_t)value << 32) : low;
      }
      if (word < b.stripe && lane < R - 1) {
        held[lane][word] = value;
      } else if (word < b.stripe) {
        Window window;
        for (int r = 0; r < R - 1; ++r) {
#pragma HLS UNROLL
          window.data[r] = held[r][word];
        }
        window.data[R - 1] = value;
        COUNT_STAGE(1);
        windows.write(window);
      }
      if (++word == span) {
        word = 0;
        if (++lane == R) {
          lane = 0;
          base += pitch;
        }
      }
    }
    for (int start = b.replay ? 0 : b.stripe; start < span; start += b.stripe) {
      const int words = span - start < b.stripe ? span - start : b.stripe;
      base = start / 2;
      word = 0;
    PointReplay:
      for (int i = 0; i < words * b.depth; ++i) {
#pragma HLS PIPELINE II=1
        Window window;
        for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
          const uint64_t pair = lines[r][base + word / 2];
          window.data[r] = (word & 1) ? pair >> 32 : (uint32_t)pair;
        }
        COUNT_STAGE(1);
        windows.write(window);
        if (++word == words) {
          word = 0;
          base += pitch;
        }
      }
    }
  }
}

// Keep the fill pipeline running across channels. If the last 64-bit
// entry is short, zero its upper word without reading past the row.
static void fillLine(WordStream &inputs, uint64_t lines[R][FLINT_LINE_DEPTH],
    int y, int c, int words, int pitch, bool stem) {
#pragma HLS INLINE
  const int slot = stem ? (y / 2) % 3 : y % 3;
  const int base = slot * (stem ? c : c / R) * pitch;
  uint32_t low = 0;
  int ic = 0, word = 0;
FillLine:
  for (int i = 0; i < c * words; ++i) {
#pragma HLS PIPELINE II=1
    const uint32_t value = inputs.read();
    if (!(word & 1))
      low = value;
    if ((word & 1) || word + 1 == words) {
      const int bank = stem ? y % 2 : ic % R;
      const int pos = base + (stem ? ic : ic / R) * pitch + word / 2;
      lines[bank][pos] = (word & 1) ? low | ((uint64_t)value << 32) : low;
    }
    if (++word == words) {
      word = 0;
      ++ic;
    }
  }
}

// Four stride-two pixels plus a neighboring stem column span at most
// eight bytes. Two adjacent on-chip reads cover any byte alignment.
static uint64_t span(const uint64_t *line, int base, int pitch, int col) {
#pragma HLS INLINE
  // Round down even when the first pixel is in the left padding.
  const int offset = (unsigned)col & 7;
  const int first = (col - offset) / 8;
  const int shift = offset * 8;
  const uint64_t lo = first >= 0 && first < pitch ? line[base + first] : 0;
  const uint64_t hi = first >= -1 && first + 1 < pitch ? line[base + first + 1] : 0;
  return shift ? (lo >> shift) | (hi << (64 - shift)) : lo;
}

// Spatial inputs use three rolling rows per bank. For 3x3, bank selects
// channel modulo four. For 6x6, banks zero and one hold even and odd rows,
// and each of nine taps consumes a 2x2 subwindow of the same channel.
static void gatherWord(const uint64_t lines[R][FLINT_LINE_DEPTH],
    Window &window, int pitch, int channels,
    int group, int row, int start, int h, int w, int sw, bool stem, int x_zero) {
#pragma HLS INLINE
  int bases[R];
#pragma HLS ARRAY_PARTITION variable=bases complete
  for (int bank = 0; bank < R; ++bank) {
#pragma HLS UNROLL
    const int y = stem ? row + ((row & 1) ^ (bank & 1)) : row;
    const int slot = stem ? (y / 2) % 3 : y % 3;
    bases[bank] = y >= 0 && y < h ? (slot * channels + group) * pitch : -1;
  }
  uint64_t spans[R];
#pragma HLS ARRAY_PARTITION variable=spans complete
  for (int bank = 0; bank < R; ++bank) {
#pragma HLS UNROLL
    spans[bank] = bases[bank] < 0 || (stem && bank >= 2) ? 0 :
        span(lines[bank], bases[bank], pitch, start);
  }
  for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
    const int y = row + (stem ? r / 2 : 0);
    const uint64_t bytes = spans[stem ? (y & 1) : r];
    uint32_t packed = 0;
    for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
      const int offset = p * sw + (stem ? r % 2 : 0);
      const int x = start + offset;
      const uint8_t value = y >= 0 && y < h && x >= 0 && x < w
          ? (uint8_t)(bytes >> (8 * offset)) : (uint8_t)x_zero;
      packed |= (uint32_t)value << (8 * p);
    }
    window.data[r] = packed;
  }
}

static void formWindows(WordStream &inputs, Windows &windows, Batch b, int x_zero) {
#pragma HLS INLINE off
  // Only this process accesses the ring. The first batch of every output
  // block starts at row zero and fills all required rows before gathering.
  static uint64_t lines[R][FLINT_LINE_DEPTH];
#pragma HLS RESET variable=lines off
#pragma HLS ARRAY_PARTITION variable=lines complete dim=1
#pragma HLS BIND_STORAGE variable=lines type=ram_2p impl=bram
  if (b.k == 1) {
    pointWindows(inputs, windows, lines, b);
    return;
  }
  const bool stem = b.k == 6;
  const int pitch = (b.w + 7) / 8;
  const int channels = stem ? b.c : b.c / R;
  const int step = stem ? 2 : 1;
  for (int iy = b.beginRow; iy < b.endRow; ++iy)
    fillLine(inputs, lines, iy, b.c, b.w / 4, pitch, stem);
  for (int x = 0; x < b.rowWords; x += b.stripe) {
    const int words = b.width(x);
    int group = 0, tap = 0, word = 0;
  WindowLoop:
    for (int i = 0; i < words * b.depth; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=4608
      Window window;
      gatherWord(lines, window, pitch, channels, group, b.firstY + step * (tap / 3),
          (b.x0 + x + word) * P * b.stride - b.left + step * (tap % 3),
          b.h, b.w, b.stride, stem, x_zero);
      COUNT_STAGE(1);
      windows.write(window);
      if (++word == words) {
        word = 0;
        if (++tap == 9) {
          tap = 0;
          ++group;
        }
      }
    }
  }
}

// One pipeline invocation per stripe, including all reduction channels and
// spatial taps. Revisit a partial sum only after at least four issue slots.
// A very short tail inserts bubbles. These consume no inputs or weights.
static void macStripes(Windows &windows, Results results[Links],
    const uint32_t weights[WeightBanks][WeightDepth], Batch b, int x_zero, int w_zero) {
#pragma HLS INLINE off
  int32_t sums[M][P][AccumDepth];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
#pragma HLS ARRAY_PARTITION variable=sums complete dim=2
#pragma HLS BIND_STORAGE variable=sums type=ram_2p impl=lutram
  for (int x = 0; x < b.rowWords; x += b.stripe) {
    Window cache[MaxWords];
#pragma HLS ARRAY_PARTITION variable=cache complete dim=1
    const int words = b.width(x);
    const int slots = b.groups * words;
    const int period = slots < 4 ? 4 : slots;
    int index = 0, word = 0, reduction = 0, base = 0;
#ifdef FLINT_MAC_TEST_IO
    ++mac_stripes;
    mac_bubbles += (period - slots) * b.depth;
#endif
  MacLoop:
    for (int i = 0; i < period * b.depth; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=4 max=36864
#pragma HLS DEPENDENCE variable=sums type=inter direction=RAW distance=4 true
      if (index < slots) {
#ifdef FLINT_MAC_TEST_IO
        ++mac_iterations;
#endif
        Window window;
        if (index < words) {
          window = windows.read();
          cache[word] = window;
        } else {
          window = cache[word];
        }
        Operand activations[P][R];
#pragma HLS ARRAY_PARTITION variable=activations complete dim=0
        for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
          for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
            activations[p][r] = center(window.data[r], p, x_zero);
          }
        }
        Result finalSums[Links];
#pragma HLS ARRAY_PARTITION variable=finalSums complete dim=1
        for (int lane = 0; lane < M; ++lane) {
#pragma HLS UNROLL
          const uint32_t packed = weights[lane % WeightBanks][base + (lane / WeightBanks) * b.depth];
          for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
            int32_t terms[R];
#pragma HLS ARRAY_PARTITION variable=terms complete
            for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
              terms[r] = product(activations[p][r], center(packed, r, w_zero));
            }
            const int32_t prior = reduction == 0 ? 0 : sums[lane][p][index];
            const int32_t dot = (terms[0] + terms[1]) + (terms[2] + terms[3]);
            const int32_t updated = prior + dot;
            sums[lane][p][index] = updated;
            finalSums[lane / Filters].data[lane % Filters][p] = updated;
          }
        }
        if (reduction == b.depth - 1) {
          for (int link = 0; link < Links; ++link) {
#pragma HLS UNROLL
            results[link].write(finalSums[link]);
          }
        }
        if (++word == words) {
          word = 0;
          base += BankReads * b.depth;
        }
      }
      if (++index == period) {
        index = 0;
        base = ++reduction;
      }
    }
  }
}

// Unpack one group while the result FIFOs accept the following group. Only
// the active channels reach the single set of four requantizers.
static void requantize(Results results[Links], uint32_t staged[BatchWords], Batch b,
    const int32_t biases[256], const uint32_t lut[P][64], int silu,
    uint32_t multiplier, int y_zero) {
#pragma HLS INLINE off
  int32_t tile[M][P][MaxWords];
#pragma HLS ARRAY_PARTITION variable=tile complete dim=1
#pragma HLS ARRAY_PARTITION variable=tile complete dim=2
#pragma HLS BIND_STORAGE variable=tile type=ram_1p impl=lutram
  for (int x = 0; x < b.rowWords; x += b.stripe) {
    const int words = b.width(x);
    for (int start = 0; start < b.active; start += M) {
    Receive:
      for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
        for (int link = 0; link < Links; ++link) {
#pragma HLS UNROLL
          const Result packet = results[link].read();
          for (int lane = 0; lane < Filters; ++lane) {
#pragma HLS UNROLL
            for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
              tile[link * Filters + lane][p][i] = packet.data[lane][p];
            }
          }
        }
      }
      const int active = b.active - start < M ? b.active - start : M;
      // Pack directly into BRAM with a batch-local CHW pitch. No AXI
      // write or FIFO consumer is needed to let this process finish.
      int dest = start * b.rowWords + x;
      int lane = 0, word = 0;
    RequantLoop:
      for (int i = 0; i < active * words; ++i) {
#pragma HLS PIPELINE II=1
        uint32_t packed = 0;
        const int32_t bias = biases[start + lane];
        for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
          const int8_t q = flint_int8::requantize(tile[lane][p][word], bias, multiplier, y_zero);
          const uint8_t code = (uint8_t)(q + 128);
          const uint8_t value = silu ?
              (uint8_t)(lut[p][code >> 2] >> (8 * (code & 3))) : (uint8_t)q;
          packed |= (uint32_t)value << (8 * p);
        }
        COUNT_STAGE(2);
        staged[dest + word] = packed;
        if (++word == words) {
          word = 0;
          ++lane;
          dest += b.rowWords;
        }
      }
    }
  }
}

// The arena has a single AXI master. Keep both it and SRAM read-only
// throughout DATAFLOW, even when the input and output regions are disjoint.
static void pipelineBatch(const uint32_t *arena, const uint32_t *sram,
    uint32_t staged[BatchWords], uint32_t src, bool local, Batch b,
    const uint32_t weights[WeightBanks][WeightDepth],
    const int32_t biases[256], const uint32_t lut[P][64],
    int x_zero, int w_zero, int y_zero, int silu, uint32_t multiplier) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  WordStream inputs;
  Windows windows;
  Results results[Links];
#pragma HLS ARRAY_PARTITION variable=results complete dim=1
#pragma HLS STREAM variable=inputs depth=2048
#pragma HLS STREAM variable=windows depth=512
#pragma HLS STREAM variable=results depth=32
#pragma HLS BIND_STORAGE variable=results type=fifo impl=lutram
  loadInputs(arena, sram, src, local, b, inputs);
  formWindows(inputs, windows, b, x_zero);
  macStripes(windows, results, weights, b, x_zero, w_zero);
  requantize(results, staged, b, biases, lut, silu, multiplier, y_zero);
}

// Both writes start only after the pipeline returns. The full CHW plane
// pitch can be much larger than the staging pitch. Keep each DDR channel
// contiguous, up to 64 words per burst.
static void commitDDR(const uint32_t staged[BatchWords], uint32_t *arena,
    uint32_t start, int plane, int active, int words) {
#pragma HLS INLINE off
  for (int c = 0; c < active; ++c) {
  StoreWords:
    for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=64
      arena[start + c * plane + i] = staged[c * words + i];
      COUNT_WORD(3);
      COUNT_STAGE(3);
    }
  }
}

static void commitLocal(const uint32_t staged[BatchWords], uint32_t *sram,
    uint32_t start, int plane, int active, int words) {
#pragma HLS INLINE off
  int word = 0;
CommitWords:
  for (int i = 0; i < active * words; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=4096
    sram[start + word] = staged[i];
    COUNT_STAGE(4);
    if (++word == words) {
      start += plane;
      word = 0;
    }
  }
}

// Interleave anchors in the weight banks with objectness first, then
// four coordinates and 80 classes. The program keeps its OIHW layout.
static int anchorRow(int row) {
#pragma HLS INLINE
  const int anchor = row >= 170 ? 2 : row >= 85 ? 1 : 0;
  const int field = row - 85 * anchor;
  const int slot = field < 4 ? field + 1 : field == 4 ? 0 : field;
  return 3 * slot + anchor;
}

static bool hasCandidate(const uint32_t staged[BatchWords], int words, int cutoff) {
#pragma HLS INLINE off
  bool any = false;
  for (int i = 0; i < 3 * words; ++i) {
#pragma HLS PIPELINE II=1
    const uint32_t object = staged[i];
    for (int p = 0; p < 4; ++p) {
#pragma HLS UNROLL
      any |= int(int8_t(object >> (8 * p))) + 128 >= cutoff;
    }
  }
  return any;
}

// Compact 255 channels staged for up to 64 pixels. Read each objectness
// word once. Only survivors need class and coordinate reads.
static int emitCandidates(const uint32_t staged[BatchWords], uint32_t *arena,
    uint32_t dst, int plane, int first, int words, int cutoff) {
#pragma HLS INLINE off
  // One 255-channel batch holds at most 16 words (64 pixels) per
  // channel. Reserve three words per anchor even if every lane passes.
  uint32_t rows[3 * 3 * P * (BatchWords / 255)];
#pragma HLS BIND_STORAGE variable=rows type=ram_1p impl=bram
  int count = 0;
  for (int a = 0; a < 3; ++a) {
    const int base = a * words;
    for (int i = 0; i < words; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
      const uint32_t obj = staged[base + i];
      for (int p = 0; p < 4; ++p) {
        const int shift = 8 * p;
        const int8_t q = (int8_t)(obj >> shift);
        if (q + 128 < cutoff)
          continue;
        int8_t best = -128;
        int label = 0;
      FindClass:
        for (int c = 0; c < 80; ++c) {
#pragma HLS PIPELINE II=1
          const int8_t score = (int8_t)(staged[base + 3 * (5 + c) * words + i] >> shift);
          if (score > best) {
            best = score;
            label = c;
          }
        }
        uint32_t coords = 0;
        for (int j = 0; j < 4; ++j) {
#pragma HLS PIPELINE II=1
          uint32_t code = (staged[base + 3 * (1 + j) * words + i] >> shift) & 255;
          coords |= code << (8 * j);
        }
        const unsigned rank = a * plane + 4 * (first + i) + p;
        rows[3 * count] = rank | (label << 16) | ((uint32_t)(uint8_t)q << 24);
        rows[3 * count + 1] = coords;
        rows[3 * count + 2] = (uint8_t)best;
        ++count;
      }
    }
  }
WriteCandidates:
  for (int j = 0; j < 3 * count; ++j) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=0 max=576
    arena[dst + j] = rows[j];
    COUNT_WORD(3);
    COUNT_STAGE(3);
  }
  return count;
}

static void runMac(uint32_t *arena, const flint::ProgramBeat *program,
    uint32_t weight, uint32_t bias, const flint::Command &cmd, int x_zero,
    int w_zero, uint32_t multiplier, int y_zero, int silu, uint32_t *sram,
    int weight_local, int bias_local) {
#pragma HLS INLINE
  const flint::Region input = cmd.input(), output = cmd.output();
  const int c = cmd.c, h = cmd.h, w = cmd.w, m = cmd.m, k = cmd.k;
  const int oh = cmd.oh, ow = cmd.ow, stride = cmd.stride;
  // One read per pixel lane during the drain. Load once per convolution, even
  // when a deep filter requires several passes over the same activation.
  uint32_t lut[P][64];
#pragma HLS ARRAY_PARTITION variable=lut complete dim=1
#pragma HLS BIND_STORAGE variable=lut type=ram_1p impl=lutram
  if (silu) {
    flint::ProgramBlock<64> table;
    table.load(program, bias + m, 64, bias_local < 0 ? -1 : bias_local + m, 2);
  LoadSiLU:
    for (int i = 0; i < 64; ++i) {
#pragma HLS PIPELINE II=1
      const uint32_t entry = table.parameter(sram, i);
      for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
        lut[p][i] = entry;
      }
    }
  }

  const bool point = k == 1;
  const bool stem = k == 6;
  const int channels = stem ? c : c / R;
  const int taps = point ? 1 : 9;
  const int depth = channels * taps;
  // Select a power-of-two output block that fits all reduction words.
  const int block = depth <= 128 ? 256 : depth <= 256 ? 128 : 64;
  const int output_words = oh * ow / 4;
  const int row_words = point ? output_words : ow / 4;
  const int rows = point ? 1 : oh;

  uint32_t weights[WeightBanks][WeightDepth];
  int32_t biases[256];
  uint32_t staged[BatchWords];
#pragma HLS BIND_STORAGE variable=staged type=ram_1p impl=bram
#pragma HLS ARRAY_PARTITION variable=weights complete dim=1
#if FLINT_MAC_CHANNELS > 8
#pragma HLS BIND_STORAGE variable=weights type=ram_2p impl=uram
#else
#pragma HLS BIND_STORAGE variable=weights type=ram_1p impl=uram
#endif

  const bool detect = cmd.op == flint::Detect;
  const bool screen = detect && cmd.b != 0;
  int emitted = 0;
OutputBlocks:
  for (int m0 = 0; m0 < m; m0 += block) {
    const int active = m - m0 < block ? m - m0 : block;
    const int groups = (active + M - 1) / M;
    // Keep at most 1024 (channel, word) pairs across all accumulator banks.
    const int stripe = active <= 64 ? MaxWords : active <= 128 ? 8 : 4;
    flint::ProgramBlock<256> biasBlock;
    biasBlock.load(program, bias + m0, active, bias_local < 0 ? -1 : bias_local + m0, 2);
  CacheBiases:
    for (int local = 0; local < active; ++local) {
#pragma HLS PIPELINE II=1
      biases[detect ? anchorRow(local) : local] = (int32_t)biasBlock.parameter(sram, local);
    }
    // Keep the eight-filter burst buffer independent of compute width. A
    // wide group takes two or four fills, some of which may be all padding.
  CacheWeights:
    for (int group = 0; group < groups * Links; ++group) {
      const int remaining = active - group * Filters;
      const int valid = remaining <= 0 ? 0 : remaining < Filters ? remaining : Filters;
      FilterGroup filters;
      if (valid) {
        const int offset = (m0 + group * Filters) * depth;
        filters.load(program, weight + offset, valid * depth,
            weight_local < 0 ? -1 : weight_local + offset, 1);
      }
    CacheLanes:
      for (int f = 0; f < Filters; ++f) {
        const int row = group * Filters + f;
        const int slot = detect && row < 255 ? anchorRow(row) : row;
        const int lane = slot % WeightBanks;
        const int base = (slot / WeightBanks) * depth;
        const int start = f * depth;
        if (f >= valid) {
        PadWeights:
          for (int i = 0; i < depth; ++i) {
#pragma HLS PIPELINE II=1
            weights[lane][base + i] = 0;
          }
        } else if (point) {
        PointWeights:
          for (int i = 0; i < depth; ++i) {
#pragma HLS PIPELINE II=1
            weights[lane][base + i] = filters.parameter(sram, start + i);
          }
        } else {
          for (int ic = 0; ic < channels; ++ic)
            packSpatial(filters, sram, start + ic * 9,
                weights, lane, base + ic * 9, stem);
        }
      }
    }

    // A full batch holds at most 4 * 1024 packed words at any width.
    // Subsequent batches on the same spatial row reuse the filled ring.
    const int batchWidth = BatchStripes * stripe;
    // The four line banks hold 8192 words. Keep whole stripes together
    // and preserve the direct streaming path for on-chip sources.
    const int span = c <= 128 ? 64 : c <= 256 ? 32 : 16;
    const int step = !point ? w / 4 : input.local() ? stripe : span;
    const uint32_t offset = output.word() + m0 * output_words;
    int loaded = 0;
    for (int y = 0; y < rows; ++y) {
      const int first = y * stride - (int)cmd.top;
      const int end = first + k < h ? first + k : h;
      for (int x0 = 0; x0 < row_words; x0 += batchWidth) {
        const int words = row_words - x0 < batchWidth ? row_words - x0 : batchWidth;
#ifndef __SYNTHESIS__
        assert(words * active <= BatchWords);
#endif
        // Screen up to 64 pixels in one stripe. Only batches with a
        // survivor need a second pass through all 255 output channels.
        bool keep = true;
        for (int pass = 0; pass < (screen ? 2 : 1); ++pass) {
          const bool objectness = screen && pass == 0;
          const Batch b{c, h, w, k, (int)cmd.left, stride, words,
                        objectness ? batchWidth : stripe, screen ? batchWidth : step, depth,
                        objectness ? 3 : active, objectness ? 1 : groups,
                        x0, first, loaded, end, objectness, pass != 0};
#ifdef FLINT_MAC_TEST_IO
          ++mac_batches;
#endif
          pipelineBatch(arena, sram, staged, input.word(), input.local(), b,
              weights, biases, lut, x_zero, w_zero, y_zero, silu, multiplier);
          if (objectness && !hasCandidate(staged, words, cmd.b)) {
            keep = false;
            break;
          }
        }
        if (!keep)
          continue;
        loaded = end;
        const uint32_t start = offset + y * row_words + x0;
        if (detect)
          emitted += emitCandidates(staged, arena, offset + 1 + 3 * emitted, oh * ow,
              x0, words, cmd.b);
        else if (output.local())
          commitLocal(staged, sram, start, output_words, active, words);
        else
          commitDDR(staged, arena, start, output_words, active, words);
      }
    }
  }
  if (detect) {
    arena[output.word()] = emitted;
    COUNT_WORD(3);
    COUNT_STAGE(3);
  }
}
} // namespace
#undef COUNT_WORD
#undef COUNT_STAGE
#endif
