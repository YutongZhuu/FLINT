// Exercise the same three launches on native HLS and the named board CUs.
// Identity filter plus 1 per pass. Use a byte complement table in pass two
// to check signed indexing, lane order and activation before an SRAM write.
template <class Launch>
bool checkResidentChain(Launch launch) {
  uint32_t x[4] = {0x01020304, 0x80818283, 0xfcfd1123, 0x70717273};
  uint32_t w[4] = {1, 256, 65536, 16777216};
  int32_t b[4 + 64] = {1, 1, 1, 1};
  auto *lut = reinterpret_cast<uint8_t *>(b + 4);
  for (int i = 0; i < 256; ++i)
    lut[i] = (uint8_t)~(i - 128);
  uint32_t y[8] = {};
  const int tail = FLINT_SRAM_WORDS - 4;
  for (int stage = 0; stage <= 1; ++stage) {
    uint32_t input[4];
    std::memcpy(input, x, sizeof(x));
    if (!launch(input, w, b, y, stage ? 4 : -1, tail, stage, 0))
      return false;
    std::memset(input, 0, sizeof(input));
    if (!launch(input, w, b, y, tail, 0, 0, 1) || !launch(input, w, b, y, 0, -1, 0, 0))
      return false;
    for (int i = 0; i < 4; ++i)
      if (y[4 + i] != ~(x[i] + 0x01010101U))
        return false;
  }
  std::printf("PASS persistent SRAM, staged input, activation LUT and output offset\n");
  return true;
}
