// KV260 CPU endpoints for the bundled INT8 detector.
#include "Detector.h"
#include "Int8Requantize.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace flint {
namespace {
constexpr int MaxSide = 640;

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

} // namespace

Detector::Projection::Projection(std::istream &file, unsigned channels)
    : channels(channels), weights(255 * channels) {
  uint32_t meta[5];
  int32_t rawBias[255];
  std::vector<int8_t> raw(weights.size());
  if (!file.read(reinterpret_cast<char *>(meta), sizeof(meta)) ||
      !file.read(reinterpret_cast<char *>(raw.data()), raw.size()) ||
      !file.read(reinterpret_cast<char *>(rawBias), sizeof(rawBias)))
    throw std::runtime_error("truncated detection projection");
  const int xz = int32_t(meta[0]), wz = int32_t(meta[1]);
  zero = int32_t(meta[2]);
  if (xz < -128 || xz > 127 || wz < -128 || wz > 127 || zero < -128 || zero > 127 ||
      meta[3] || !flint_int8::isPositiveNormalMultiplier(meta[4]))
    throw std::runtime_error("invalid detection projection");
  std::memcpy(&multiplier, &meta[4], sizeof(multiplier));
  // Fold the input zero point into a per-filter constant once per program.
  for (unsigned row = 0; row < 255; ++row) {
    int sum = 0;
    for (unsigned k = row * channels; k < (row + 1) * channels; ++k) {
      weights[k] = raw[k] - wz;
      sum += weights[k];
    }
    bias[row] = int64_t(rawBias[row]) - xz * sum;
  }
}

int Detector::Projection::code(unsigned row, int32_t sum) const {
  // Use the binary32 operations emulated by the FPGA, including ties to even.
  // Clamp before conversion so even a product that overflows to infinity is safe.
  const float scaled = float(sum + bias[row]) * multiplier;
  return int(std::clamp(std::nearbyint(scaled), float(-128 - zero), float(127 - zero))) + zero + 128;
}

// The positive multiplier preserves dot-product order. Search with the
// kernel's exact rounding rule, including ties and output saturation.
int Detector::Projection::minSum(unsigned row, int cutoff) const {
  int end = channels * 128 * 255 + 1;
  int first = 1 - end;
  while (first < end) {
    const int mid = first + (end - first) / 2;
    if (code(row, mid) < cutoff)
      first = mid + 1;
    else
      end = mid;
  }
  return first;
}

std::vector<int32_t> Detector::Projection::objectness(const int8_t *input, unsigned plane) const {
  // At the largest stride (32), each dimension is still a multiple of four.
  // Keep their three accumulators in NEON registers across input channels.
  constexpr unsigned width = 16;
  std::vector<int32_t> sums(3 * plane);
  for (unsigned offset = 0; offset < plane; offset += width) {
    int32_t a[width]{}, b[width]{}, c[width]{};
    for (unsigned k = 0; k < channels; ++k) {
      const auto *x = input + k * plane + offset;
      for (unsigned i = 0; i < width; ++i) {
        a[i] += x[i] * weights[4 * channels + k];
        b[i] += x[i] * weights[(85 + 4) * channels + k];
        c[i] += x[i] * weights[(170 + 4) * channels + k];
      }
    }
    std::copy_n(a, width, sums.data() + offset);
    std::copy_n(b, width, sums.data() + plane + offset);
    std::copy_n(c, width, sums.data() + 2 * plane + offset);
  }
  return sums;
}

Detector::Detector(const char *path, Region input, const std::vector<Region> &outputs, bool compact)
    : width(input.w), height(input.h), compact(compact), inputOffset(input.offset()) {
  if (input.c != 3 || std::max(width, height) != MaxSide || std::min(width, height) < 384 ||
      width % 128 || height % 128 || outputs.size() != 3)
    throw std::runtime_error("unexpected detector I/O");
  const bool project = outputs[0].c != 255;
  if (project && compact)
    throw std::runtime_error("compact output requires FPGA detection layers");
  for (unsigned level = 0; level < 3; ++level) {
    const auto &out = outputs[level];
    if (out.c != (project ? 64U << level : 255U) ||
        out.h != (input.h >> (level + 3)) || out.w != (input.w >> (level + 3)))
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
  if (project)
    for (const auto &out : outputs)
      projections.emplace_back(file, out.c);
  if (file.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("detector tables disagree with program outputs");
}

Image Detector::prepare(const char *path, int8_t *arena) const {
  std::ifstream file(path, std::ios::binary);
  return prepare(file, arena);
}

Image Detector::prepare(std::istream &file, int8_t *arena) const {
  std::string magic;
  int w, h, maximum;
  if (!(file >> magic >> w >> h >> maximum) || magic != "P6" || maximum != 255 ||
      file.get() != '\n' || w <= 0 || h <= 0 || w > 16384 || h > 16384)
    throw std::runtime_error("expected an 8-bit RGB PPM image");
  const double scale = std::min(double(width) / w, double(height) / h);
  const int nw = std::max(1, int(std::nearbyint(w * scale)));
  const int nh = std::max(1, int(std::nearbyint(h * scale)));
  Image image{w, h, (width - nw) / 2, (height - nh) / 2, float(scale)};
  const int stride = width, plane = stride * height;
  auto *pixels = arena + inputOffset;
  const auto pad = quantize[114];
  // The FPGA reuses the input between launches. Rewrite just the border
  // and store the resized pixels once, directly in the mapped input.
  for (int c = 0; c < 3; ++c) {
    auto *band = pixels + c * plane;
    std::fill_n(band, image.top * stride, pad);
    std::fill(band + (image.top + nh) * stride, band + plane, pad);
  }
  // The bundled table subtracts 128. Selecting that path outside the
  // pixel loop lets the Arm compiler vectorize all three channels.
  bool centered = true;
  for (int i = 0; i < 256; ++i)
    centered &= quantize[i] == i - 128;
  auto output = [&](int y, auto sample) {
    auto *dst = pixels + (y + image.top) * stride + image.left;
    if (nw < stride)
      for (int c = 0; c < 3; ++c) {
        auto *row = dst + c * plane;
        std::fill(row - image.left, row, pad);
        std::fill(row + nw, row + (stride - image.left), pad);
      }
    auto store = [&](auto encode) {
      for (int x = 0; x < nw; ++x)
        for (int c = 0; c < 3; ++c)
          dst[c * plane + x] = encode(sample(c, x));
    };
    if (centered)
      store([](int v) { return v - 128; });
    else
      store([&](int v) { return quantize[v]; });
  };
  std::vector<uint8_t> row(w * 3);
  auto readRow = [&] {
    if (!file.read(reinterpret_cast<char *>(row.data()), row.size()))
      throw std::runtime_error("truncated PPM image");
  };
  if (w == nw && h == nh) {
    for (int y = 0; y < h; ++y) {
      readRow();
      output(y, [&](int c, int x) { return row[3 * x + c]; });
    }
    return image;
  }
  const auto horizontal = filters(w, nw), vertical = filters(h, nh);
  const int step = nw > 2 && w % nw == 0 ? w / nw : 0;
  // At integer reductions every interior column has column 1's filter.
  // Pair equal weights before multiplying. Odd steps have a single
  // center tap and a trailing zero, so reflect one position earlier.
  // Rounding each normalized tap adds at most 0.5. At the 16,384-pixel
  // limit, 255 * (Unit + 8192) + Unit/2 < 256 * Unit in either pass.
  auto resizeRow = [&](uint8_t *dst, int taps, bool paired = false, int stride = 1) {
    const int edge = paired ? 1 : 0;
    for (int x = edge; x < nw - edge; x += stride) {
      const int first = paired ? x * taps - taps / 2 : horizontal.first[x];
      const auto *src = row.data() + 3 * first;
      const auto *weights = horizontal.taps.data() + (paired ? 2 * taps : x * taps);
      unsigned sum[3] = {Unit / 2, Unit / 2, Unit / 2};
      for (int j = 0; j < taps; ++j) {
        const int k = paired ? 2 * taps - 1 - (taps & 1) - j : j;
        for (int c = 0; c < 3; ++c)
          sum[c] += (src[3 * j + c] + (k == j ? 0 : src[3 * k + c])) * weights[j];
      }
      for (int c = 0; c < 3; ++c)
        dst[c * nw + x] = sum[c] / Unit;
    }
  };
  // Each source row is read once. Keep just the rows covered by a vertical filter.
  const int window = vertical.width;
  std::vector<uint8_t> resized(window * nw * 3);
  int next = 0;
  for (int y = 0; y < nh; ++y) {
    // Keep the inner loop contiguous so the Arm compiler can vectorize it.
    unsigned sums[3 * MaxSide];
    std::fill_n(sums, 3 * nw, Unit / 2);
    for (int j = 0; j < window; ++j) {
      const int source = vertical.first[y] + j;
      const unsigned tap = vertical.taps[y * window + j];
      auto *src = resized.data() + (source % window) * nw * 3;
      if (source == next) {
        readRow();
        // Keep clipped endpoints separate and unroll common camera ratios.
        if (step == 2 || step == 3 || step == 4 || step == 6) {
          resizeRow(src, horizontal.width, false, nw - 1);
          if (step == 2)
            resizeRow(src, 2, true);
          else if (step == 3)
            resizeRow(src, 3, true);
          else if (step == 4)
            resizeRow(src, 4, true);
          else
            resizeRow(src, 6, true);
        } else if (horizontal.width == 2)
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
    output(y, [&](int c, int x) { return int(sums[c * nw + x] / Unit); });
  }
  return image;
}

// ORT can round the sigmoid slightly below zero. Include threshold ties.
static void gates(const float *p, float threshold, bool *accept) {
  auto [low, high] = std::minmax_element(p, p + 256);
  for (unsigned j = 0; j < 256; ++j)
    accept[j] = std::max(p[j] * *low, p[j] * *high) >= threshold;
}

unsigned Detector::cutoff(unsigned level, float threshold) const {
  const float *p = heads[level].probability;
  bool accept[256];
  gates(p, threshold, accept);
  const unsigned first = std::find(accept, accept + 256, true) - accept;
  // Any class or objectness value in a surviving product must be in
  // this suffix. Only there must the INT8 class ordering be exact.
  float peak = -1;
  for (unsigned i = 0; i < 256; ++i) {
    if (i >= first && (!accept[i] || p[i] <= peak))
      throw std::runtime_error("unsupported compact detector calibration");
    peak = std::max(peak, p[i]);
  }
  return first;
}

unsigned Detector::candidateCount(const int8_t *src, unsigned plane) {
  uint32_t n;
  std::memcpy(&n, src, sizeof(n));
  if (n > 3 * plane)
    throw std::runtime_error("invalid detector count");
  return n;
}

std::vector<Detection> Detector::decode(const Image &image, const int8_t *arena, float threshold) const {
  std::array<std::vector<Detection>, 80> candidates;
  unsigned next = 0;
  for (unsigned level = 0; level < 3; ++level) {
    const auto &head = heads[level];
    const unsigned stride = 8U << level;
    const unsigned n = width / stride, plane = n * (height / stride);
    // A compact batch visits all three anchors before advancing to the
    // next pixels. Keep dense anchor order for suppression ties.
    const unsigned rank = next;
    next += 3 * plane;
    auto append = [&](unsigned anchor, unsigned i, int object, unsigned best, float probability, auto code) {
      const float score = probability * head.probability[object];
      if (score < threshold)
        return;
      const float x = (head.probability[code(0)] * 2 + (i % n - .5f)) * stride;
      const float y = (head.probability[code(1)] * 2 + (i / n - .5f)) * stride;
      const float w = head.size[anchor][0][code(2)] / 2;
      const float h = head.size[anchor][1][code(3)] / 2;
      candidates[best].push_back({best, score, x - w, y - h, x + w, y + h, rank + anchor * plane + i});
    };
    if (compact) {
      const auto *src = arena + offsets[level];
      const unsigned nrows = candidateCount(src, plane);
      for (unsigned j = 0; j < nrows; ++j) {
        const auto *r = src + 4 + CandidateBytes * j;
        const unsigned index = uint8_t(r[0]) | (uint8_t(r[1]) << 8);
        const unsigned label = uint8_t(r[2]);
        if (index >= 3 * plane || label >= 80)
          throw std::runtime_error("invalid detector record");
        append(index / plane, index % plane, r[3] + 128, label, head.probability[r[8] + 128],
               [&](unsigned c) { return r[c + 4] + 128; });
      }
      continue;
    }
    bool accept[256];
    gates(head.probability, threshold, accept);
    const int cutoff = std::find(accept, accept + 256, true) - accept;
    if (cutoff == 256)
      continue;
    const auto *src = arena + offsets[level];
    const auto *projection = projections.empty() ? nullptr : &projections[level];
    std::vector<int32_t> sums;
    if (projection)
      sums = projection->objectness(src, plane);
    for (unsigned anchor = 0; anchor < 3; ++anchor) {
      const unsigned first = anchor * 85;
      const int lower = projection ? projection->minSum(first + 4, cutoff) : 0;
      for (unsigned i = 0; i < plane; ++i) {
        if (projection && sums[anchor * plane + i] < lower)
          continue;
        const int object = projection ? projection->code(first + 4, sums[anchor * plane + i])
                                      : src[(first + 4) * plane + i] + 128;
        if (!accept[object])
          continue;
        // Gather one surviving pixel, then reuse it for every class and box.
        int16_t pixel[256];
        if (projection)
          for (unsigned k = 0; k < projection->channels; ++k)
            pixel[k] = src[k * plane + i];
        auto code = [&](unsigned channel) {
          unsigned row = first + channel;
          if (!projection)
            return src[row * plane + i] + 128;
          const int16_t *w = projection->weights.data() + row * projection->channels;
          int32_t sum = 0;
          for (unsigned k = 0; k < projection->channels; ++k)
            sum += w[k] * pixel[k];
          return projection->code(row, sum);
        };
        unsigned best = 0;
        float probability = head.probability[code(5)];
        for (unsigned cls = 1; cls < 80; ++cls) {
          const float p = head.probability[code(5 + cls)];
          if (p > probability) {
            probability = p;
            best = cls;
          }
        }
        append(anchor, i, object, best, probability, code);
      }
    }
  }
  // Match Python on equal scores. Classes stay in label order, and within
  // each class the later anchor wins regardless of the score cutoff.
  auto higher = [](const Detection &a, const Detection &b) {
    if (a.score != b.score) return a.score > b.score;
    return a.label == b.label ? a.rank > b.rank : a.label < b.label;
  };
  std::vector<Detection> boxes;
  for (auto &group : candidates) {
    std::sort(group.begin(), group.end(), higher);
    const size_t start = boxes.size();
    for (const auto &box : group)
      if (std::none_of(boxes.begin() + start, boxes.end(),
              [&](const Detection &b) { return iou(box, b) > .45f; }))
        boxes.push_back(box);
  }
  std::sort(boxes.begin(), boxes.end(), higher);
  for (auto &box : boxes) {
    for (auto x : {&box.x0, &box.x1})
      *x = std::clamp((*x - image.left) / image.scale, 0.f, float(image.width));
    for (auto y : {&box.y0, &box.y1})
      *y = std::clamp((*y - image.top) / image.scale, 0.f, float(image.height));
  }
  return boxes;
}

void Detector::report(const std::vector<Detection> &boxes, std::FILE *out) const {
  std::fprintf(out, "FLINT_DETECTIONS count=%zu\n", boxes.size());
  for (auto &b : boxes)
    std::fprintf(out, "FLINT_DETECTION class_id=%u label=%s score=%.4f box_xyxy=%.1f,%.1f,%.1f,%.1f\n",
        b.label, labels[b.label].c_str(), b.score, b.x0, b.y0, b.x1, b.y1);
}
} // namespace flint
