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
constexpr int Unit = 1 << 22;

struct Filters {
  int width;
  std::vector<int> first, taps;
};

Filters filters(int in, int out) {
  const double scale = double(in) / out, radius = std::max(1., scale);
  const int width = std::min(in, int(std::ceil(2 * radius)));
  Filters f{width, std::vector<int>(out), std::vector<int>(out * width)};
  for (int i = 0; i < out; ++i) {
    const double center = (i + .5) * scale;
    const int begin = std::max(0, int(center - radius + .5));
    // Keep clipped filters inside the row. Rounding can include one
    // extra zero-weight endpoint when upsampling (e.g. 3 to 47).
    f.first[i] = std::min(begin, in - width);
    const int end = std::min(f.first[i] + width, int(center + radius + .5));
    auto weight = [&](int x) {
      return std::max(0., 1 - std::abs((x - center + .5) * (1 / radius)));
    };
    double total = 0;
    for (int x = begin; x < end; ++x)
      total += weight(x);
    for (int x = begin; x < end; ++x)
      f.taps[i * width + x - f.first[i]] = int(weight(x) / total * Unit + .5);
  }
  return f;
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

static Image letterbox(const char *path) {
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
  image.pixels.assign(3 * Side * Side, 114 - 128);
  auto output = [&](int c, int y) {
    return image.pixels.data() + (c * Side + y + image.top) * Side + image.left;
  };
  std::vector<uint8_t> row(w * 3);
  auto readRow = [&] {
    if (!file.read(reinterpret_cast<char *>(row.data()), row.size()))
      throw std::runtime_error("truncated PPM image");
  };
  if (w == nw && h == nh) {
    for (int y = 0; y < h; ++y) {
      readRow();
      auto *dst = output(0, y);
      for (int x = 0; x < w; ++x)
        for (int c = 0; c < 3; ++c)
          dst[c * Side * Side + x] = row[3 * x + c] - 128;
    }
    return image;
  }
  const auto horizontal = filters(w, nw), vertical = filters(h, nh);
  // Rounding each normalized tap adds at most 0.5. At the 16,384-pixel
  // limit, 255 * (Unit + 8192) + Unit/2 < 256 * Unit in either pass.
  auto resizeRow = [&](uint8_t *dst, int taps) {
    for (int x = 0; x < nw; ++x) {
      const auto *src = row.data() + horizontal.first[x] * 3;
      unsigned r = Unit / 2, g = Unit / 2, b = Unit / 2;
      for (int j = 0; j < taps; ++j) {
        const unsigned tap = horizontal.taps[x * taps + j];
        r += src[0] * tap;
        g += src[1] * tap;
        b += src[2] * tap;
        src += 3;
      }
      dst[x] = r / Unit;
      dst[nw + x] = g / Unit;
      dst[nw * 2 + x] = b / Unit;
    }
  };
  // Each source row is read once. Keep just the rows covered by a vertical filter.
  const int window = vertical.width;
  std::vector<uint8_t> resized(window * nw * 3);
  int next = 0;
  for (int y = 0; y < nh; ++y) {
    // Keep the inner loop contiguous so the Arm compiler can vectorize it.
    unsigned sums[3 * Side];
    std::fill_n(sums, 3 * nw, Unit / 2);
    for (int j = 0; j < window; ++j) {
      const int source = vertical.first[y] + j;
      const unsigned tap = vertical.taps[y * window + j];
      auto *src = resized.data() + (source % window) * nw * 3;
      if (source == next) {
        readRow();
        // Let the compiler unroll upsampling and common 720p/1080p filters.
        if (horizontal.width == 2)
          resizeRow(src, 2);
        else if (horizontal.width == 4)
          resizeRow(src, 4);
        else if (horizontal.width == 6)
          resizeRow(src, 6);
        else
          resizeRow(src, horizontal.width);
        ++next;
      }
      for (int i = 0; i < 3 * nw; ++i)
        sums[i] += src[i] * tap;
    }
    for (int c = 0; c < 3; ++c) {
      auto *dst = output(c, y);
      for (int x = 0; x < nw; ++x)
        dst[x] = int(sums[c * nw + x] / Unit) - 128;
    }
  }
  return image;
}

Image Detector::prepare(const char *path) const {
  // The bundled quantizer subtracts 128. Keep the RGB loops vectorizable
  // and remap once, including padding, for other calibration tables.
  auto image = letterbox(path);
  for (int i = 0; i < 256; ++i) {
    if (quantize[i] == i - 128)
      continue;
    for (auto &v : image.pixels)
      v = quantize[v + 128];
    break;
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
