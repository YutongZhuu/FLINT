#pragma once
#include "Detector.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <future>
#include <limits>
#include <stdexcept>
#include <thread>

namespace flint {
// Only this thread owns XRT. Preflight proves the next input and previous
// outputs are disjoint, so the CPU tasks can share the inactive mapping.
template<class Infer>
void replay(const Detector &detector, const std::string &dir, unsigned sources,
            unsigned runs, unsigned period, int8_t *firstArena, int8_t *secondArena,
            Infer infer, int8_t *cpuArena = nullptr) {
  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  auto prepare = [&](unsigned id, int8_t *arena) {
    return detector.prepare((dir + "/" + std::to_string(id % sources) + ".ppm").c_str(), arena);
  };
  prepare(0, firstArena);
  infer(firstArena); // exclude first launch and pinned parameter fill
  if (cpuArena) {
    prepare(0, cpuArena);
    infer(cpuArena);
  }
  std::vector<std::vector<Detection>> reference(std::min(sources, runs));
  // Use the shortest measured launch so a stall cannot schedule a long sleep.
  double fastest = std::numeric_limits<double>::max();
  for (const std::string mode : {cpuArena ? "cpu" : "serial", "ordered", "latest"}) {
    // Video compares every frame in order, at a common arrival rate.
    if (mode == "latest" && (cpuArena || !period)) break;
    auto *front = mode == "cpu" ? cpuArena : firstArena;
    auto *back = secondArena;
    const bool overlap = mode == "ordered" || mode == "latest";
    const auto policy = overlap ? std::launch::async : std::launch::deferred;
    std::vector<double> ages;
    unsigned queue = 0, refreshed = 0;
    double prep = 0, batch = 0, decode = 0;
    const auto cpu = std::clock();
    const auto epoch = Clock::now();
    auto now = [&] { return Ms(Clock::now() - epoch).count(); };
    struct Frame {
      unsigned first, id, waiting;
      double arrival, requested, start, ready;
      Image image;
    };
    auto available = [&](double time, unsigned first) {
      return unsigned(std::clamp(time / period, double(first), double(runs - 1)));
    };
    auto take = [&](unsigned first, unsigned wake, int8_t *arena) {
      const double requested = now();
      if (period)
        std::this_thread::sleep_until(epoch + std::chrono::milliseconds(int64_t(wake) * period));
      const double start = now();
      const unsigned newest = period ? available(start, first) : first;
      const unsigned id = mode == "latest" ? newest : first;
      auto image = prepare(id, arena);
      return Frame{first, id, newest - first, period ? double(id) * period : start,
                   requested, start, now(), image};
    };
    auto pending = std::async(policy, take, 0U, 0U, front);
    std::future<void> output;
    while (pending.valid()) {
      auto frame = pending.get();
      auto *arena = front;
      if (overlap) std::swap(front, back);
      // With two arrivals per launch, an eager resize will be obsolete
      // before admission. Time it for the next launch and only refresh
      // if the prepared pixels still waited a full camera period.
      const bool skipAhead = mode == "latest" && fastest >= 2 * period;
      const double since = skipAhead ? frame.ready : frame.arrival;
      if (mode == "latest" && frame.first && frame.id + 1 < runs && now() >= since + period) {
        frame = take(frame.first, frame.first, arena);
        ++refreshed;
      }
      if (frame.id + 1 < runs) {
        // Allow for both wake-up delay and resize time. An already
        // queued frame could only be prepared after we requested it.
        const auto next = frame.id + 1;
        const double due = std::max(frame.arrival, frame.requested);
        const double lead = std::max(0., frame.ready - due - period);
        const auto wake = skipAhead ? available(now() + fastest - lead, next) : next;
        pending = std::async(policy, take, next, wake, front);
      }
      const double submit = now();
      infer(arena);
      const double completed = now();
      fastest = std::min(fastest, completed - submit);
      // Finish reading the previous outputs before the next FPGA launch.
      if (output.valid()) output.get();
      output = std::async(policy, [&, frame, arena, submit, completed] {
        const auto start = now();
        auto boxes = detector.decode(frame.image, arena);
        const auto done = now();
        const unsigned source = frame.id % sources;
        auto &gold = reference[source];
        if (!overlap && frame.id < sources)
          gold = boxes;
        else if (boxes != gold)
          throw std::runtime_error("detection mismatch at frame " + std::to_string(frame.id));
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
        if (!cpuArena) detector.report(boxes);
      });
      if (!overlap) output.get();
    }
    if (output.valid()) output.get();
    const double total = now(), cpuPct = 1e5 * (std::clock() - cpu) / CLOCKS_PER_SEC / total;
    std::sort(ages.begin(), ages.end());
    const size_t n = ages.size();
    std::fprintf(stderr, "FLINT_STREAM mode=%s period_ms=%u delivered=%zu dropped=%zu max_queue=%u resizes=%zu "
        "total_ms=%.3f fps=%.3f p50_ms=%.3f p95_ms=%.3f cpu_pct=%.2f "
        "prepare_ms=%.3f batch_ms=%.3f decode_ms=%.3f\n",
        mode.c_str(), period, n, runs - n, queue, n + refreshed, total, 1000 * n / total, ages[(n - 1) / 2],
        ages[(95 * n - 1) / 100], cpuPct, prep / n, batch / n, decode / n);
  }
  // Emit the shared boxes once, outside both timed video passes.
  if (cpuArena)
    for (const auto &boxes : reference) detector.report(boxes);
  std::fprintf(stderr, "FLINT_VERIFY stage=%s status=pass frames=%u sources=%u\n",
      cpuArena ? "video" : "stream", runs, sources);
}
} // namespace flint
