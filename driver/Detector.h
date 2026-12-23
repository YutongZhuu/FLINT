#pragma once

#include "Npu.h"
#include <string>
#include <vector>

namespace flint {
struct Image {
  int width, height, left, top;
  float scale;
  std::vector<int8_t> pixels; // quantized CHW
};

struct Detection {
  unsigned label;
  float score;
  float x0, y0, x1, y1;
  unsigned rank = 0;
};

class Detector {
  int width, height;
  uint32_t offsets[3];
  int8_t quantize[256];
  struct Head {
    float probability[256], size[3][2][256];
  } heads[3];
  std::string labels[80];

public:
  Detector(const char *path, Region input, const std::vector<Region> &outputs);
  Image prepare(const char *path) const;
  std::vector<Detection> decode(const Image &image, const int8_t *arena, float threshold = .25f) const;
  void report(const std::vector<Detection> &boxes) const;
};
} // namespace flint
