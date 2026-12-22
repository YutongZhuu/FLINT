#ifndef FLINT_MAC_CORE_H
#define FLINT_MAC_CORE_H

#include "Npu.h"
#include "Int8Requantize.h"
#include "ProgramBlock.h"

#ifdef FLINT_MAC_TEST_IO
#define COUNT_WORD(port) (++mac_words[port])
#else
#define COUNT_WORD(port) ((void)0)
#endif

namespace {
constexpr int M = 8; // output channels
constexpr int P = 4; // adjacent pixels
constexpr int R = 4; // reduction lanes
constexpr int MaxWords = 16; // 64 pixels per stripe
constexpr int WeightDepth = 4096;
constexpr int AccumDepth = 128;
static_assert((256 / M) * 128 <= WeightDepth, "large output block");
static_assert((128 / M) * 256 <= WeightDepth, "medium output block");
static_assert((64 / M) * (128 * 9 / R) <= WeightDepth, "deepest reduction");
static_assert((64 / M) * MaxWords == AccumDepth, "accumulator capacity");
static_assert((512 / R) * (MaxWords / 2) <= FLINT_LINE_DEPTH, "pointwise inputs");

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

// Each step consumes four input words and eight weight words. Keep the
// accumulator address unique within a call. The next reduction step starts
// only after all writes from this one have completed.
static void multiply(const uint32_t window[MaxWords][R],
    const uint32_t weights[M][WeightDepth], int32_t sums[M][P][AccumDepth],
    int words, int groups, int reduction, int depth, int x_zero, int w_zero) {
#pragma HLS INLINE off
  int word = 0;
  int base = reduction;
MacLoop:
  for (int i = 0; i < groups * words; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=128
#pragma HLS DEPENDENCE variable=sums inter false
    Operand activations[P][R];
#pragma HLS ARRAY_PARTITION variable=activations complete dim=0
    for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
      const uint32_t packed = window[word][r];
      for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
        activations[p][r] = center(packed, p, x_zero);
      }
    }
    for (int lane = 0; lane < M; ++lane) {
#pragma HLS UNROLL
      const uint32_t packed = weights[lane][base];
      for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
        int32_t terms[R];
#pragma HLS ARRAY_PARTITION variable=terms complete
        for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
          terms[r] = product(activations[p][r], center(packed, r, w_zero));
        }
        const int32_t prior = reduction == 0 ? 0 : sums[lane][p][i];
        sums[lane][p][i] = prior + (terms[0] + terms[1]) + (terms[2] + terms[3]);
      }
    }
    if (++word == words) {
      word = 0;
      base += depth;
    }
  }
}

// One group of M filters in their original OIHW order. macShape() bounds
// depth to 128 words for 1x1, 288 for 3x3 and 36 for the stem.
using FilterGroup = flint::ProgramBlock<M * (128 * 9 / R)>;

// One block of 36 OIHW bytes represents either four 3x3 channels or one
// 6x6 channel. Transpose once on load, matching the input window's R lanes.
static void packSpatial(const FilterGroup &src, const uint32_t *sram,
    uint32_t start, uint32_t weights[M][WeightDepth],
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

// Read only complete AXI words. A partial final 64-bit entry is padded
// locally and never causes a read into the next row or past the buffer.
static void loadRow(const uint32_t *x, const uint32_t *sram,
    int src_offset, uint32_t start, int count,
    uint64_t lines[R][FLINT_LINE_DEPTH], int bank, int base) {
#pragma HLS INLINE
  uint32_t low = 0;
LoadWords:
  for (int i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
    uint32_t value;
    if (src_offset < 0) {
      value = x[start + i];
      COUNT_WORD(0);
    } else {
      value = sram[src_offset + start + i];
    }
    if (!(i & 1))
      low = value;
    if ((i & 1) || i + 1 == count)
      lines[bank][base + i / 2] = (i & 1) ? low | ((uint64_t)value << 32) : low;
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
static void gather(const uint64_t lines[R][FLINT_LINE_DEPTH],
    uint32_t window[MaxWords][R], int words, int pitch, int channels,
    int group, int row, int col, int h, int w, int sw, bool stem, int x_zero) {
#pragma HLS INLINE
  int bases[R];
#pragma HLS ARRAY_PARTITION variable=bases complete
  for (int bank = 0; bank < R; ++bank) {
#pragma HLS UNROLL
    const int y = stem ? row + ((row & 1) ^ (bank & 1)) : row;
    const int slot = stem ? (y / 2) % 3 : y % 3;
    bases[bank] = y >= 0 && y < h ? (slot * channels + group) * pitch : -1;
  }
GatherWords:
  for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
    const int start = col + i * P * sw;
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
      window[i][r] = packed;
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
  const int pitch = (w + 7) / 8;
  // Select a power-of-two output block that fits all reduction words.
  const int block = depth <= 128 ? 256 : depth <= 256 ? 128 : 64;
  const int input_words = h * w / 4;
  const int output_words = oh * ow / 4;
  const int row_words = point ? output_words : ow / 4;
  const int rows = point ? 1 : oh;

  uint32_t weights[M][WeightDepth];
  int32_t biases[256];
  uint64_t lines[R][FLINT_LINE_DEPTH];
  uint32_t window[MaxWords][R];
  int32_t sums[M][P][AccumDepth];
#pragma HLS ARRAY_PARTITION variable=weights complete dim=1
#pragma HLS BIND_STORAGE variable=weights type=ram_1p impl=uram
#pragma HLS ARRAY_PARTITION variable=lines complete dim=1
#pragma HLS BIND_STORAGE variable=lines type=ram_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=window complete dim=2
#pragma HLS ARRAY_PARTITION variable=sums complete dim=1
#pragma HLS ARRAY_PARTITION variable=sums complete dim=2
#pragma HLS BIND_STORAGE variable=sums type=ram_2p impl=lutram

OutputBlocks:
  for (int m0 = 0; m0 < m; m0 += block) {
    const int active = m - m0 < block ? m - m0 : block;
    const int groups = (active + M - 1) / M;
    // Trade spatial extent for channel reuse within the same 128 addresses.
    const int stripe = groups <= 8 ? MaxWords : groups <= 16 ? 8 : 4;
    flint::ProgramBlock<256> biasBlock;
    biasBlock.load(program, bias + m0, active, bias_local < 0 ? -1 : bias_local + m0, 2);
  CacheBiases:
    for (int local = 0; local < active; ++local) {
#pragma HLS PIPELINE II=1
      biases[local] = (int32_t)biasBlock.parameter(sram, local);
    }
    // Read adjacent filters together before transposing into the MAC banks.
    // The last group can be partial, so only fetch valid output channels.
  CacheWeights:
    for (int group = 0; group < groups; ++group) {
      const int remaining = active - group * M;
      const int valid = remaining < M ? remaining : M;
      const int offset = (m0 + group * M) * depth;
      const int base = group * depth;
      FilterGroup filters;
      filters.load(program, weight + offset, valid * depth,
          weight_local < 0 ? -1 : weight_local + offset, 1);
    CacheLanes:
      for (int lane = 0; lane < M; ++lane) {
        const int start = lane * depth;
        if (lane >= valid) {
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

    int loaded = 0;
  OutputRows:
    for (int y = 0; y < rows; ++y) {
      const int first_y = y * stride - top;
      // Only new rows enter the ring. A pointwise layer instead traverses
      // each channel as one flat plane, including non-word-aligned widths.
      if (!point) {
        const int end = first_y + k < h ? first_y + k : h;
      LoadNewRows:
        for (int iy = loaded; iy < end; ++iy) {
          const int slot = stem ? (iy / 2) % 3 : iy % 3;
        LoadChannels:
          for (int ic = 0; ic < c; ++ic) {
            const int bank = stem ? iy % 2 : ic % R;
            const int group = stem ? ic : ic / R;
            const uint32_t offset = (uint32_t)ic * input_words;
            loadRow(x, sram, src_offset, offset + iy * (w / 4), w / 4, lines, bank,
                (slot * channels + group) * pitch);
          }
        }
        loaded = end > 0 ? end : 0;
      }
    Stripes:
      for (int x0 = 0; x0 < row_words; x0 += stripe) {
        const int words = row_words - x0 < stripe ? row_words - x0 : stripe;
        if (point) {
        LoadPoint:
          for (int ic = 0; ic < c; ++ic) {
            const uint32_t offset = (uint32_t)ic * input_words;
            loadRow(x, sram, src_offset, offset + x0, words, lines, ic % R,
                (ic / R) * (stripe / 2));
          }
        }
      ReductionGroups:
        for (int group = 0; group < channels; ++group) {
        Taps:
          for (int tap = 0; tap < taps; ++tap) {
            if (point) {
            PointWindow:
              for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
                for (int r = 0; r < R; ++r) {
#pragma HLS UNROLL
                  const uint64_t pair = lines[r][group * (stripe / 2) + i / 2];
                  window[i][r] = (uint32_t)(pair >> (32 * (i & 1)));
                }
              }
            } else {
              const int step = stem ? 2 : 1;
              gather(lines, window, words, pitch, channels, group,
                  first_y + step * (tap / 3), x0 * P * stride - left + step * (tap % 3),
                  h, w, stride, stem, x_zero);
            }
            multiply(window, weights, sums, words, groups, group * taps + tap,
                depth, x_zero, w_zero);
          }
        }
      Drain:
        for (int local = 0; local < active; ++local) {
          const uint32_t offset = (uint32_t)(m0 + local) * output_words;
          const int32_t b = biases[local];
        StoreWords:
          for (int i = 0; i < words; ++i) {
#pragma HLS PIPELINE II=1
            uint32_t packed = 0;
            for (int p = 0; p < P; ++p) {
#pragma HLS UNROLL
              const int32_t sum = sums[local % M][p][(local / M) * words + i];
              const int8_t q = flint_int8::requantize(sum, b, multiplier, y_zero);
              const uint8_t code = (uint8_t)(q + 128);
              const uint8_t value = silu ?
                  (uint8_t)(lut[p][code >> 2] >> (8 * (code & 3))) : (uint8_t)q;
              packed |= (uint32_t)value << (8 * p);
            }
            const uint32_t index = offset + y * row_words + x0 + i;
            if (dst_offset < 0) {
              output[output_base + index] = packed;
              COUNT_WORD(3);
            } else {
              sram[dst_offset + index] = packed;
            }
          }
        }
      }
    }
  }
}
} // namespace
#undef COUNT_WORD
#endif
