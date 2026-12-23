#pragma once
#include "Detector.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <future>
#include <stdexcept>
#include <thread>

namespace flint {
// infer() keeps the returned FPGA outputs valid through the next launch.
// Only this thread owns XRT. The two CPU tasks each own one frame.
template<class Infer>
void replay(const Detector &detector, const std::string &dir, unsigned sources,
            unsigned runs, unsigned period, Infer infer) {
  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  auto prepare = [&](unsigned id) {
    return detector.prepare((dir + "/" + std::to_string(id % sources) + ".ppm").c_str());
  };
  infer(prepare(0), false); // exclude first launch and pinned parameter fill
  std::vector<std::vector<Detection>> reference(std::min(sources, runs));
  for (const std::string mode : {"serial", "ordered", "latest"}) {
    if (!period && mode == "latest") break; // on-demand input has no backlog
    const bool overlap = mode != "serial";
    const auto policy = overlap ? std::launch::async : std::launch::deferred;
    std::vector<double> ages;
    unsigned queue = 0;
    double prep = 0, batch = 0, decode = 0;
    const auto cpu = std::clock();
    const auto epoch = Clock::now();
    auto now = [&] { return Ms(Clock::now() - epoch).count(); };
    struct Frame {
      unsigned first, id, waiting;
      double arrival, start, ready;
      Image image;
    };
    auto take = [&](unsigned first) {
      if (period)
        std::this_thread::sleep_until(epoch + std::chrono::milliseconds(int64_t(first) * period));
      const double start = now();
      const unsigned newest = period ? unsigned(std::clamp(start / period, double(first), double(runs - 1))) : first;
      const unsigned id = mode == "latest" ? newest : first;
      auto image = prepare(id);
      return Frame{first, id, newest - first, period ? double(id) * period : start,
                   start, now(), std::move(image)};
    };
    auto pending = std::async(policy, take, 0U);
    std::future<void> output;
    while (pending.valid()) {
      auto frame = pending.get();
      // Under overload a prepared frame can go stale during the previous
      // launch. Refresh once at admission, without starving a slow resizer.
      if (mode == "latest" && frame.first && frame.id + 1 < runs && now() >= frame.arrival + period)
        frame = take(frame.first);
      if (frame.id + 1 < runs)
        pending = std::async(policy, take, frame.id + 1);
      const double submit = now();
      const auto *arena = infer(frame.image, overlap);
      const double completed = now();
      // Release the previous mapping before it can be reused by the next launch.
      if (output.valid()) output.get();
      output = std::async(policy, [&, frame = std::move(frame), arena, submit, completed] {
        const auto start = now();
        auto boxes = detector.decode(frame.image, arena);
        const auto done = now();
        const unsigned source = frame.id % sources;
        auto &gold = reference[source];
        if (!overlap && frame.id < sources)
          gold = boxes;
        else if (!std::equal(boxes.begin(), boxes.end(), gold.begin(), gold.end(),
            [](const Detection &a, const Detection &b) {
              return a.label == b.label && a.score == b.score && a.x0 == b.x0 &&
                  a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1;
            }))
          throw std::runtime_error("serial mismatch at frame " + std::to_string(frame.id));
        for (unsigned i = frame.first; i < frame.id; ++i)
          std::fprintf(stderr, "FLINT_DROP mode=latest id=%u arrival_ms=%.3f\n", i, double(i) * period);
        queue = std::max(queue, frame.waiting);
        prep += frame.ready - frame.start;
        batch += completed - submit;
        decode += done - start;
        ages.push_back(done - frame.arrival);
        std::fprintf(stderr, "FLINT_FRAME mode=%s id=%u source=%u arrival_ms=%.3f queued=%u "
            "prepare_ms=%.3f batch_ms=%.3f decode_ms=%.3f age_ms=%.3f\n", mode.c_str(),
            frame.id, source, frame.arrival, frame.waiting, frame.ready - frame.start,
            completed - submit, done - start, ages.back());
        detector.report(boxes);
      });
      if (!overlap) output.get();
    }
    if (output.valid()) output.get();
    const double total = now(), cpuPct = 1e5 * (std::clock() - cpu) / CLOCKS_PER_SEC / total;
    std::sort(ages.begin(), ages.end());
    const size_t n = ages.size();
    std::fprintf(stderr, "FLINT_STREAM mode=%s period_ms=%u delivered=%zu dropped=%zu max_queue=%u "
        "total_ms=%.3f fps=%.3f p50_ms=%.3f p95_ms=%.3f cpu_pct=%.2f "
        "prepare_ms=%.3f batch_ms=%.3f decode_ms=%.3f\n",
        mode.c_str(), period, n, runs - n, queue, total, 1000 * n / total, ages[(n - 1) / 2],
        ages[(95 * n - 1) / 100], cpuPct, prep / n, batch / n, decode / n);
  }
  std::fprintf(stderr, "FLINT_VERIFY stage=stream status=pass frames=%u sources=%u\n", runs, sources);
}
} // namespace flint
