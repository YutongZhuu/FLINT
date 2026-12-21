#ifndef FLINT_MAC_INT8_H
#define FLINT_MAC_INT8_H

#include <stdint.h>

#define FLINT_MAC_CU1 "mac_i8:{mac_i8_1}"
#define FLINT_MAC_CU2 "mac_i8:{mac_i8_2}"
#define FLINT_LINE_DEPTH 1024
#define FLINT_SRAM_WORDS 65536

// -1 selects the external port. Otherwise use a word offset in this CU's
// persistent activation store. Stage copies an external input before use.
static inline int flint_mac_region(int offset, uint32_t words) {
  return offset == -1 || (offset >= 0 && offset < FLINT_SRAM_WORDS &&
      words <= (uint32_t)(FLINT_SRAM_WORDS - offset));
}

static inline int flint_mac_layout(int src, uint32_t xwords, int dst,
    uint32_t ywords, int stage) {
  return flint_mac_region(src, xwords) && flint_mac_region(dst, ywords) &&
      (stage == 0 || (stage == 1 && src >= 0)) &&
      (src < 0 || dst < 0 || (uint32_t)src + xwords <= (uint32_t)dst ||
          (uint32_t)dst + ywords <= (uint32_t)src);
}

// Shared by the C dispatcher, XRT and hardware. Bound all address arithmetic
// before narrowing to 32-bit offsets. Other shapes use the host convolution.
static inline int flint_mac_supports(int n, int c, int h, int w, int m,
    int oh, int ow, int k, int left, int top, int sh, int sw) {
  if (n <= 0 || n > 65535 || c <= 0 || c > 512 || m <= 0 || m > 65535 ||
      h <= 0 || h > 32767 || w <= 0 || w > 32767 ||
      oh <= 0 || oh > 32767 || ow <= 0 || ow > 32767 ||
      left < 0 || left > 32767 || top < 0 || top > 32767 ||
      sh < 1 || sh > 2 || sw < 1 || sw > 2 ||
      (uint64_t)n * c * h * w > UINT32_MAX ||
      (uint64_t)n * m * oh * ow > UINT32_MAX)
    return 0;
  if (k == 1)
    return !(c % 4) && !((h * w) % 4) && h == oh && w == ow &&
           left == 0 && top == 0 && sh == 1 && sw == 1;
  if (w % 4 || ow % 4)
    return 0;
  if (k == 3 && c <= 128 && !(c % 4))
    return 3 * (c / 4) * ((w + 7) / 8) <= FLINT_LINE_DEPTH;
  if (k == 6 && c <= 4)
    return 3 * c * ((w + 7) / 8) <= FLINT_LINE_DEPTH;
  return 0;
}

#ifdef __cplusplus
extern "C" {
#endif

// NCHW input/output and OIHW weights. Four consecutive signed bytes per
// little-endian word. Bias is in accumulator units, multiplier is FP32 bits.
// When silu is set, bias[m..m+64) holds 256 INT8 outputs indexed by q+128.
// output_base counts 32-bit words in the external output buffer.
void mac_i8(const uint32_t *x, const uint32_t *weight, const int32_t *bias,
    uint32_t *output, int n, int c, int h, int w, int m, int oh, int ow,
    int k, int left, int top, int sh, int sw, int x_zero, int w_zero,
    uint32_t multiplier, int y_zero, int src_offset, int dst_offset, int stage,
    int silu, uint32_t output_base);

#ifdef __cplusplus
}
#endif
#endif
