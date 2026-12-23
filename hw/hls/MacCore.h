#ifndef FLINT_MAC_CORE_H
#define FLINT_MAC_CORE_H

#include <hls_stream.h>
#include "Npu.h"
#include "Int8Requantize.h"
#include "ProgramBlock.h"

#ifdef FLINT_MAC_TEST_IO
extern "C" uint64_t mac_iterations, mac_stripes, mac_bubbles;
extern "C" uint64_t mac_stages[5], mac_batches;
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

struct Block {
  int c, h, w, k, left, top, stride;
  int rows, rowWords, stripe, depth, active, groups;
  int y0, x0; // origin of this batch in output rows and packed words
  int width(int x) const { return rowWords - x < stripe ? rowWords - x : stripe; }

  // Exclusive input row limit after producing n spatial rows. Later batches
  // of the same row reuse the entire ring loaded by the first batch.
  int rowsLoaded(int n) const {
    if (!n)
      return 0;
    const int end = (n - 1) * stride - top + k;
    return end < h ? end : h;
  }
  int firstInputRow() const { return rowsLoaded(y0 + (x0 != 0)); }
};

// Spatial layers traverse new rows in channel order once per output block.
// Pointwise layers visit the same CHW planes in flat stripes.
static void loadInputs(const uint32_t *x, const uint32_t *sram, int src,
    Block b, WordStream &inputs) {
#pragma HLS INLINE off
  const bool point = b.k == 1;
  const int plane = b.h * b.w / 4;
  const int step = point ? b.stripe : b.w / 4;
  const int begin = point ? b.x0 : b.firstInputRow() * step;
  const int end = point ? b.x0 + b.rowWords : b.rowsLoaded(b.y0 + b.rows) * step;
  for (int offset = begin; offset < end; offset += step) {
    const int count = end - offset < step ? end - offset : step;
    for (int ic = 0; ic < b.c; ++ic) {
      const int start = ic * plane + offset;
    LoadWords:
      for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
        COUNT_STAGE(0);
        if (src < 0) {
          inputs.write(x[start + i]);
          COUNT_WORD(0);
        } else {
          inputs.write(sram[src + start + i]);
        }
      }
    }
  }
}

// As each fourth channel arrives, emit its windows directly. Only the
// preceding three channels of this stripe need buffering for pointwise MACs.
static void pointWindows(WordStream &inputs, Windows &windows, Block b) {
#pragma HLS INLINE
  uint32_t held[R - 1][MaxWords];
#pragma HLS ARRAY_PARTITION variable=held complete dim=1
  for (int x = 0; x < b.rowWords; x += b.stripe) {
    const int words = b.width(x);
    int word = 0, lane = 0;
  PointLoop:
    for (int i = 0; i < words * b.c; ++i) {
#pragma HLS PIPELINE II=1
      const uint32_t value = inputs.read();
      if (lane < R - 1) {
        held[lane][word] = value;
      } else {
        Window window;
        for (int r = 0; r < R - 1; ++r) {
#pragma HLS UNROLL
          window.data[r] = held[r][word];
        }
        window.data[R - 1] = value;
        COUNT_STAGE(1);
        windows.write(window);
      }
      if (++word == words) {
        word = 0;
        lane = (lane + 1) % R;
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

static void formWindows(WordStream &inputs, Windows &windows, Block b, int x_zero) {
#pragma HLS INLINE off
  // Only this process accesses the ring. The first batch of every output
  // block starts at row zero and fills all required rows before gathering.
  static uint64_t lines[R][FLINT_LINE_DEPTH];
#pragma HLS RESET variable=lines off
#pragma HLS ARRAY_PARTITION variable=lines complete dim=1
#pragma HLS BIND_STORAGE variable=lines type=ram_2p impl=bram
  if (b.k == 1) {
    pointWindows(inputs, windows, b);
    return;
  }
  const bool stem = b.k == 6;
  const int pitch = (b.w + 7) / 8;
  const int channels = stem ? b.c : b.c / R;
  const int step = stem ? 2 : 1;
  int loaded = b.firstInputRow();
  for (int y = b.y0; y < b.y0 + b.rows; ++y) {
    const int first = y * b.stride - b.top;
    const int end = b.rowsLoaded(y + 1);
    for (int iy = loaded; iy < end; ++iy)
      fillLine(inputs, lines, iy, b.c, b.w / 4, pitch, stem);
    loaded = end;
    for (int x = 0; x < b.rowWords; x += b.stripe) {
      const int words = b.width(x);
      int group = 0, tap = 0, word = 0;
    WindowLoop:
      for (int i = 0; i < words * b.depth; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=4608
        Window window;
        gatherWord(lines, window, pitch, channels, group, first + step * (tap / 3),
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
}

// One pipeline invocation per stripe, including all reduction channels and
// spatial taps. Revisit a partial sum only after at least four issue slots.
// A very short tail inserts bubbles. These consume no inputs or weights.
static void macStripes(Windows &windows, Results results[Links],
    const uint32_t weights[WeightBanks][WeightDepth], Block b, int x_zero, int w_zero) {
#pragma HLS INLINE off
  int32_t sums[M][P][AccumDepth];
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
#pragma HLS ARRAY_PARTITION variable=sums complete dim=2
#pragma HLS BIND_STORAGE variable=sums type=ram_2p impl=lutram
  for (int y = 0; y < b.rows; ++y) {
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
}

// Unpack one group while the result FIFOs accept the following group. Only
// the active channels reach the single set of four requantizers.
static void requantize(Results results[Links], WordStream &codes, Block b,
    const int32_t biases[256], const uint32_t lut[P][64], int silu,
    uint32_t multiplier, int y_zero) {
#pragma HLS INLINE off
  int32_t tile[M][P][MaxWords];
#pragma HLS ARRAY_PARTITION variable=tile complete dim=1
#pragma HLS ARRAY_PARTITION variable=tile complete dim=2
#pragma HLS BIND_STORAGE variable=tile type=ram_1p impl=lutram
  for (int y = 0; y < b.rows; ++y) {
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
          codes.write(packed);
          if (++word == words) {
            word = 0;
            ++lane;
          }
        }
      }
    }
  }
}

static void storeOutputs(WordStream &codes, Block b, uint32_t *output,
    uint32_t staged[BatchWords], bool local, uint32_t offset) {
#pragma HLS INLINE off
  const int plane = b.rowWords * b.rows;
  for (int y = 0; y < b.rows; ++y) {
    for (int x = 0; x < b.rowWords; x += b.stripe) {
      const int words = b.width(x);
      for (int c = 0; c < b.active; ++c) {
        const uint32_t start = (local ? 0 : offset) + c * plane + y * b.rowWords + x;
      StoreWords:
        for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
          COUNT_STAGE(3);
          const uint32_t value = codes.read();
          if (local) {
            staged[start + i] = value;
          } else {
            output[start + i] = value;
            COUNT_WORD(3);
          }
        }
      }
    }
  }
}

// SRAM is strictly read-only in DATAFLOW. Even disjoint ranges of the
// same on-chip array trigger a read-before-write violation in Vitis 2024.2.
static void pipelineBlock(const uint32_t *x, uint32_t *output, const uint32_t *sram,
    uint32_t staged[BatchWords], int src, bool local, uint32_t offset, Block b,
    const uint32_t weights[WeightBanks][WeightDepth],
    const int32_t biases[256], const uint32_t lut[P][64],
    int x_zero, int w_zero, int y_zero, int silu, uint32_t multiplier) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  WordStream inputs, codes;
  Windows windows;
  Results results[Links];
#pragma HLS ARRAY_PARTITION variable=results complete dim=1
#pragma HLS STREAM variable=inputs depth=2048
#pragma HLS STREAM variable=windows depth=512
#pragma HLS STREAM variable=results depth=32
#pragma HLS STREAM variable=codes depth=2048
#pragma HLS BIND_STORAGE variable=results type=fifo impl=lutram
  loadInputs(x, sram, src, b, inputs);
  formWindows(inputs, windows, b, x_zero);
  macStripes(windows, results, weights, b, x_zero, w_zero);
  requantize(results, codes, b, biases, lut, silu, multiplier, y_zero);
  storeOutputs(codes, b, output, staged, local, offset);
}

// Commit a packed, single-row batch after the last input read. The full
// CHW plane pitch can be much larger than the local staging pitch.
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

// Negative offsets read from DDR. Other offsets select the shared SRAM.
static void runMac(const uint32_t *x, const flint::ProgramBeat *program,
    uint32_t weight, uint32_t bias, uint32_t *output, int c, int h, int w, int m,
    int oh, int ow, int k, int left, int top, int stride, int x_zero,
    int w_zero, uint32_t multiplier, int y_zero, int src_offset, int dst_offset,
    int silu, uint32_t output_base, uint32_t *sram,
    int weight_local, int bias_local) {
#pragma HLS INLINE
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
      biases[local] = (int32_t)biasBlock.parameter(sram, local);
    }
    // Keep the eight-filter burst buffer independent of compute width. A
    // wide group takes two or four fills, some of which may be all padding.
  CacheWeights:
    for (int group = 0; group < groups * Links; ++group) {
      const int remaining = active - group * Filters;
      const int valid = remaining <= 0 ? 0 : remaining < Filters ? remaining : Filters;
      const int base = (group * Filters / WeightBanks) * depth;
      FilterGroup filters;
      if (valid) {
        const int offset = (m0 + group * Filters) * depth;
        filters.load(program, weight + offset, valid * depth,
            weight_local < 0 ? -1 : weight_local + offset, 1);
      }
    CacheLanes:
      for (int f = 0; f < Filters; ++f) {
        const int lane = (group * Filters) % WeightBanks + f;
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

    // DDR keeps a single invocation for the whole output block. SRAM
    // batches split only at stripe boundaries, preserving reduction order.
    const bool local = dst_offset >= 0;
    const int batchRows = local ? 1 : rows;
    const int batchWidth = local ? BatchStripes * stripe : row_words;
    const uint32_t offset = output_base + (uint32_t)m0 * output_words;
    for (int y = 0; y < rows; y += batchRows) {
      for (int x0 = 0; x0 < row_words; x0 += batchWidth) {
        const int words = row_words - x0 < batchWidth ? row_words - x0 : batchWidth;
        const Block b{c, h, w, k, left, top, stride, batchRows, words, stripe, depth,
                      active, groups, y, x0};
#ifdef FLINT_MAC_TEST_IO
        ++mac_batches;
#endif
        pipelineBlock(x, output, sram, staged, src_offset, local, offset, b,
            weights, biases, lut, x_zero, w_zero, y_zero, silu, multiplier);
        if (local)
          commitLocal(staged, sram, dst_offset + offset + y * row_words + x0,
              output_words, active, words);
      }
    }
  }
}
} // namespace
#undef COUNT_WORD
#undef COUNT_STAGE
#endif
