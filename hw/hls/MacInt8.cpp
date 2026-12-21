#include "MacCore.h"

extern "C" void mac_i8(const uint32_t *x, const uint32_t *weight,
    const int32_t *bias, uint32_t *output, int n, int c, int h, int w, int m,
    int oh, int ow, int k, int left, int top, int sh, int sw, int x_zero,
    int w_zero, uint32_t multiplier, int y_zero, int src_offset, int dst_offset,
    int stage, int silu, uint32_t output_base) {
#pragma HLS INTERFACE m_axi port=x offset=slave bundle=gmem0 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=weight offset=slave bundle=gmem1 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=bias offset=slave bundle=gmem2
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem3 max_write_burst_length=64 num_write_outstanding=16
#pragma HLS INTERFACE s_axilite port=x bundle=control
#pragma HLS INTERFACE s_axilite port=weight bundle=control
#pragma HLS INTERFACE s_axilite port=bias bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=n bundle=control
#pragma HLS INTERFACE s_axilite port=c bundle=control
#pragma HLS INTERFACE s_axilite port=h bundle=control
#pragma HLS INTERFACE s_axilite port=w bundle=control
#pragma HLS INTERFACE s_axilite port=m bundle=control
#pragma HLS INTERFACE s_axilite port=oh bundle=control
#pragma HLS INTERFACE s_axilite port=ow bundle=control
#pragma HLS INTERFACE s_axilite port=k bundle=control
#pragma HLS INTERFACE s_axilite port=left bundle=control
#pragma HLS INTERFACE s_axilite port=top bundle=control
#pragma HLS INTERFACE s_axilite port=sh bundle=control
#pragma HLS INTERFACE s_axilite port=sw bundle=control
#pragma HLS INTERFACE s_axilite port=x_zero bundle=control
#pragma HLS INTERFACE s_axilite port=w_zero bundle=control
#pragma HLS INTERFACE s_axilite port=multiplier bundle=control
#pragma HLS INTERFACE s_axilite port=y_zero bundle=control
#pragma HLS INTERFACE s_axilite port=src_offset bundle=control
#pragma HLS INTERFACE s_axilite port=dst_offset bundle=control
#pragma HLS INTERFACE s_axilite port=stage bundle=control
#pragma HLS INTERFACE s_axilite port=silu bundle=control
#pragma HLS INTERFACE s_axilite port=output_base bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

  if (!x || !weight || !bias || !output ||
      !flint_mac_supports(n, c, h, w, m, oh, ow, k, left, top, sh, sw) ||
      !myaccel_int8::isPositiveNormalMultiplier(multiplier))
    return;

  const uint32_t xwords = (uint32_t)n * c * h * w / 4;
  const uint32_t ywords = (uint32_t)n * m * oh * ow / 4;
  if (!flint_mac_layout(src_offset, xwords, dst_offset, ywords, stage) ||
      (silu != 0 && silu != 1) || (output_base && dst_offset >= 0) ||
      output_base > UINT32_MAX - ywords)
    return;

  // One private store per linked instance. The runtime tracks live regions
  // and never consumes a word until the producing launch has completed.
  static uint32_t sram[FLINT_SRAM_WORDS];
#pragma HLS BIND_STORAGE variable=sram type=ram_1p impl=uram
#pragma HLS RESET variable=sram off
  runMac(x, weight, bias, output, n, c, h, w, m, oh, ow, k, left, top, sh, sw,
      x_zero, w_zero, multiplier, y_zero, src_offset, dst_offset, stage, silu,
      output_base, sram, -1, -1);
}
