// Exercise the same three launches on native HLS and the named board CUs.
// Identity filter plus 1 per pass. Poison the external input after pass one.
template <class Launch>
bool checkResidentChain(Launch launch) {
  uint32_t x[4] = {0x01020304, 0x10111213, 0x20212223, 0x30313233};
  uint32_t w[4] = {1, 256, 65536, 16777216};
  int32_t b[4] = {1, 1, 1, 1};
  uint32_t y[4] = {};
  const int tail = FLINT_SRAM_WORDS - 4;
  for (int stage = 0; stage <= 1; ++stage) {
    uint32_t input[4];
    std::memcpy(input, x, sizeof(x));
    if (!launch(input, w, b, y, stage ? 4 : -1, tail, stage))
      return false;
    std::memset(input, 0, sizeof(input));
    if (!launch(input, w, b, y, tail, 0, 0) || !launch(input, w, b, y, 0, -1, 0))
      return false;
    for (int i = 0; i < 4; ++i)
      if (y[i] != x[i] + 0x03030303U)
        return false;
  }
  std::printf("PASS persistent SRAM chain and staged input\n");
  return true;
}
