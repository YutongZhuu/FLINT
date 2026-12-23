#pragma once

#include "Npu.h"
#include <cstdio>
#include <istream>
#include <string>
#include <vector>

namespace flint {
struct Image {
  int width, height, left, top;
  float scale;
};

struct Detection {
  unsigned label;
  float score;
  float x0, y0, x1, y1;
  unsigned rank = 0;

  bool operator==(const Detection &b) const {
    return label == b.label && score == b.score && x0 == b.x0 && y0 == b.y0 &&
           x1 == b.x1 && y1 == b.y1;
  }
};

class Detector {
  int width, height;
  bool compact;
  uint32_t inputOffset, offsets[3];
  int8_t quantize[256];
  struct Head {
    float probability[256], size[3][2][256];
  } heads[3];
  std::string labels[80];

  struct Projection {
    unsigned channels;
    int zero;
    float multiplier;
    int64_t bias[255];
    std::vector<int16_t> weights;
    Projection(std::istream &file, unsigned channels);
    int code(unsigned row, int32_t sum) const;
    int minSum(unsigned row, int cutoff) const;
    std::vector<int32_t> objectness(const int8_t *input, unsigned plane) const;
  };
  std::vector<Projection> projections;

public:
  static constexpr float Confidence = .25f;
  Detector(const char *path, Region input, const std::vector<Region> &outputs, bool compact = false);
  unsigned cutoff(unsigned level, float threshold = Confidence) const;
  static unsigned candidateCount(const int8_t *src, unsigned plane);
  Image prepare(const char *path, int8_t *arena) const;
  Image prepare(std::istream &file, int8_t *arena) const;
  std::vector<Detection> decode(const Image &image, const int8_t *arena, float threshold = Confidence) const;
  void report(const std::vector<Detection> &boxes, std::FILE *out = stderr) const;
};
} // namespace flint
