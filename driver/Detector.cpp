// KV260 CPU endpoints for the bundled 640x640 INT8 detector.
#include "Detector.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace flint {
namespace {
constexpr int Side = 640;

// Separable bilinear resampling with a widened filter for shrinking images.
// Match Pillow's RGB rounding after each pass, including the clipped edges.
struct Filter {
  int first;
  std::vector<int> taps;
};
constexpr int Unit = 1 << 22;

std::vector<Filter> filters(int in, int out) {
  const double scale = double(in) / out, radius = std::max(1., scale);
  std::vector<Filter> result(out);
  for (int i = 0; i < out; ++i) {
    auto &f = result[i];
    const double center = (i + .5) * scale;
    f.first = std::max(0, int(center - radius + .5));
    const int end = std::min(in, int(center + radius + .5));
    auto weight = [&](int x) {
      return std::max(0., 1 - std::abs((x - center + .5) * (1 / radius)));
    };
    double total = 0;
    for (int x = f.first; x < end; ++x)
      total += weight(x);
    for (int x = f.first; x < end; ++x)
      f.taps.push_back(int(weight(x) / total * Unit + .5));
  }
  return result;
}

uint8_t sample(const uint8_t *src, int stride, const Filter &filter) {
  int sum = Unit / 2;
  int i = filter.first;
  for (int tap : filter.taps)
    sum += src[i++ * stride] * tap;
  return std::min(255, sum / Unit);
}

float iou(const Detection &a, const Detection &b) {
  float w = std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
  float h = std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
  float area = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0);
  return w * h / std::max(area - w * h, 1e-9f);
}

// Equal INT8 scores are common. Match the Arm NumPy argsort partition
// order before reversing each class, including its 16-element cutoff.
using Iter = std::vector<Detection>::iterator;
void orderScores(Iter begin, Iter end) {
  auto less = [](const Detection &a, const Detection &b) { return a.score < b.score; };
  while (end - begin > 16) {
    Iter last = end - 1, mid = begin + (last - begin) / 2;
    if (less(*mid, *begin)) std::iter_swap(mid, begin);
    if (less(*last, *mid)) std::iter_swap(last, mid);
    if (less(*mid, *begin)) std::iter_swap(mid, begin);
    Iter pivot = last - 1, lo = begin, hi = pivot;
    std::iter_swap(mid, pivot);
    for (;;) {
      do { ++lo; } while (less(*lo, *pivot));
      do { --hi; } while (less(*pivot, *hi));
      if (lo >= hi) break;
      std::iter_swap(lo, hi);
    }
    std::iter_swap(lo, pivot);
    // Recurse on the shorter side to bound stack use.
    if (lo - begin < last - lo) {
      orderScores(begin, lo);
      begin = lo + 1;
    } else {
      orderScores(lo + 1, end);
      end = lo;
    }
  }
  for (auto it = begin; it != end; ++it)
    std::rotate(std::upper_bound(begin, it, *it, less), it, it + 1);
}
} // namespace

Detector::Detector(const char *path, Region input, const std::vector<Region> &outputs) {
  if (input.c != 3 || input.h != Side || input.w != Side || outputs.size() != 3)
    throw std::runtime_error("unexpected detector I/O");
  for (unsigned level = 0; level < 3; ++level) {
    const auto &out = outputs[level];
    if (out.c != 255 || out.h != (80U >> level) || out.w != out.h)
      throw std::runtime_error("unexpected detector output");
    offsets[level] = out.offset();
  }
  std::ifstream file(path, std::ios::binary);
  char magic[4];
  if (!file.read(magic, 4) || std::string(magic, 4) != "YOL1" ||
      !file.read(reinterpret_cast<char *>(quantize), sizeof(quantize)) ||
      !file.read(reinterpret_cast<char *>(heads), sizeof(heads)))
    throw std::runtime_error("missing or invalid detector tables");
  for (auto &head : heads) {
    for (float p : head.probability)
      if (!(p >= -1e-6f && p <= 1.000001f))
        throw std::runtime_error("invalid probability");
    for (auto &anchor : head.size)
      for (auto &axis : anchor)
        for (float value : axis)
          if (!(value >= 0 && value <= 65536))
            throw std::runtime_error("invalid box size");
  }
  for (auto &label : labels)
    if (!std::getline(file, label) || label.empty())
      throw std::runtime_error("missing detector label");
}

Image Detector::prepare(const char *path) const {
  std::ifstream file(path, std::ios::binary);
  std::string magic;
  int w, h, maximum;
  if (!(file >> magic >> w >> h >> maximum) || magic != "P6" || maximum != 255 ||
      file.get() != '\n' || w <= 0 || h <= 0 || w > 16384 || h > 16384)
    throw std::runtime_error("expected an 8-bit RGB PPM image");
  const double scale = double(Side) / std::max(w, h);
  const int nw = std::max(1, int(std::nearbyint(w * scale)));
  const int nh = std::max(1, int(std::nearbyint(h * scale)));
  Image image{w, h, (Side - nw) / 2, (Side - nh) / 2, float(scale), {}};
  const auto horizontal = filters(w, nw), vertical = filters(h, nh);
  std::vector<uint8_t> row(w * 3), resized(h * nw * 3);
  for (int y = 0; y < h; ++y) {
    if (!file.read(reinterpret_cast<char *>(row.data()), row.size()))
      throw std::runtime_error("truncated PPM image");
    for (int x = 0; x < nw; ++x)
      for (int c = 0; c < 3; ++c)
        resized[(y * nw + x) * 3 + c] = sample(row.data() + c, 3, horizontal[x]);
  }
  image.pixels.assign(3 * Side * Side, quantize[114]);
  for (int y = 0; y < nh; ++y)
    for (int x = 0; x < nw; ++x)
      for (int c = 0; c < 3; ++c) {
        auto value = sample(resized.data() + 3 * x + c, 3 * nw, vertical[y]);
        image.pixels[(c * Side + y + image.top) * Side + x + image.left] = quantize[value];
      }
  return image;
}

std::vector<Detection> Detector::decode(const Image &image, const int8_t *arena, float threshold) const {
  std::array<std::vector<Detection>, 80> candidates;
  for (unsigned level = 0; level < 3; ++level) {
    const auto &head = heads[level];
    const unsigned n = 80 >> level, plane = n * n;
    // ORT's sigmoid can round just below zero. Bound the final FP32
    // product using both calibrated extrema, including threshold ties.
    auto [low, high] = std::minmax_element(head.probability, head.probability + 256);
    bool accept[256];
    for (int j = 0; j < 256; ++j) {
      float p = head.probability[j];
      accept[j] = std::max(p * *low, p * *high) >= threshold;
    }
    for (unsigned anchor = 0; anchor < 3; ++anchor) {
      const auto *base = arena + offsets[level] + anchor * 85 * plane;
      // Scan the contiguous objectness plane before touching any other channel.
      for (unsigned i = 0; i < plane; ++i) {
        auto code = [&](unsigned c) { return base[c * plane + i] + 128; };
        const int object = code(4);
        if (!accept[object])
          continue;
        unsigned best = 0;
        float probability = head.probability[code(5)];
        for (unsigned cls = 1; cls < 80; ++cls) {
          const float p = head.probability[code(5 + cls)];
          if (p > probability) {
            probability = p;
            best = cls;
          }
        }
        const float score = probability * head.probability[object];
        if (score < threshold)
          continue;
        const float x = (head.probability[code(0)] * 2 + (i % n - .5f)) * (Side / n);
        const float y = (head.probability[code(1)] * 2 + (i / n - .5f)) * (Side / n);
        const float w = head.size[anchor][0][code(2)] / 2;
        const float h = head.size[anchor][1][code(3)] / 2;
        candidates[best].push_back({best, score, x - w, y - h, x + w, y + h});
      }
    }
  }
  std::vector<Detection> boxes;
  for (auto &group : candidates) {
    orderScores(group.begin(), group.end());
    const size_t start = boxes.size();
    for (auto it = group.rbegin(); it != group.rend(); ++it)
      if (std::none_of(boxes.begin() + start, boxes.end(),
              [&](const Detection &b) { return iou(*it, b) > .45f; })) {
        it->rank = boxes.size();
        boxes.push_back(*it);
      }
  }
  std::sort(boxes.begin(), boxes.end(), [](const Detection &a, const Detection &b) {
    return a.score == b.score ? a.rank < b.rank : a.score > b.score;
  });
  for (auto &box : boxes) {
    for (auto x : {&box.x0, &box.x1})
      *x = std::clamp((*x - image.left) / image.scale, 0.f, float(image.width));
    for (auto y : {&box.y0, &box.y1})
      *y = std::clamp((*y - image.top) / image.scale, 0.f, float(image.height));
  }
  return boxes;
}

void Detector::report(const std::vector<Detection> &boxes) const {
  std::fprintf(stderr, "FLINT_DETECTIONS count=%zu\n", boxes.size());
  for (auto &b : boxes)
    std::fprintf(stderr, "FLINT_DETECTION class_id=%u label=%s score=%.4f box_xyxy=%.1f,%.1f,%.1f,%.1f\n",
        b.label, labels[b.label].c_str(), b.score, b.x0, b.y0, b.x1, b.y1);
}
} // namespace flint
