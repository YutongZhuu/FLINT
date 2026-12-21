#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "onnx-mlir/Runtime/OMTensor.h"
#include "onnx-mlir/Runtime/OMTensorList.h"
#ifdef FLINT_CONV_METRICS
#include <atomic>
#include <future>
#include <sstream>
#include "conv_metrics.h"
#endif

extern "C" OMTensorList *run_main_graph(OMTensorList *inputs);
extern "C" void omInstrumentPrint() __attribute__((weak));

namespace {
using Clock = std::chrono::steady_clock;
using TensorList = std::unique_ptr<OMTensorList, decltype(&omTensorListDestroy)>;

constexpr int64_t kChannels = 3;
constexpr int64_t kHeight = 640;
constexpr int64_t kWidth = 640;
constexpr int64_t kElements = kChannels * kHeight * kWidth;

double milliseconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

std::vector<float> loadInput(const std::string &path) {
  std::vector<float> data(kElements);
  if (path.empty())
    return data; // Black, already-normalized image.

  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open input file: " + path);
  input.read(reinterpret_cast<char *>(data.data()),
             static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (input.gcount() != static_cast<std::streamsize>(data.size() * sizeof(float)) ||
      input.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error(
        "input must contain exactly 1x3x640x640 float32 values in NCHW order");
  if (!std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("nonfinite model input");
  return data;
}

TensorList makeInputs(std::vector<float> &inputData) {
  int64_t inputShape[] = {1, kChannels, kHeight, kWidth};
  OMTensor *input = omTensorCreate(
      inputData.data(), inputShape, 4, ONNX_TYPE_FLOAT);
  if (!input)
    throw std::runtime_error("failed to create input tensor");
  OMTensor *inputArray[] = {input};
  TensorList inputs(omTensorListCreate(inputArray, 1), omTensorListDestroy);
  if (!inputs) {
    omTensorDestroy(input);
    throw std::runtime_error("failed to create input list");
  }
  return inputs;
}

void printShape(const OMTensor *tensor) {
  const int64_t rank = omTensorGetRank(tensor);
  const int64_t *shape = omTensorGetShape(tensor);
  std::cout << "output shape: [";
  for (int64_t i = 0; i < rank; ++i)
    std::cout << (i ? ", " : "") << shape[i];
  std::cout << "]\n";
}

OMTensor *checkedOutput(OMTensorList *outputs) {
  if (!outputs || omTensorListGetSize(outputs) < 1)
    throw std::runtime_error("model did not return an output");
  OMTensor *output = omTensorListGetOmtByIndex(outputs, 0);
  if (!output || omTensorGetDataType(output) != ONNX_TYPE_FLOAT ||
      omTensorGetRank(output) != 3)
    throw std::runtime_error("expected rank-3 float predictions");
  const int64_t *shape = omTensorGetShape(output);
  if (shape[0] != 1 || shape[1] < 1 || shape[2] < 6)
    throw std::runtime_error("unexpected YOLO output layout");
  auto *values = static_cast<const float *>(omTensorGetDataPtr(output));
  if (!values || !std::all_of(values, values + omTensorGetNumElems(output),
                     [](float value) { return std::isfinite(value); }))
    throw std::runtime_error("missing or nonfinite YOLO predictions");
  return output;
}

#ifdef FLINT_CONV_METRICS
int iterationCount(const std::string &text, int minimum) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("expected a decimal iteration count");
  const int count = std::stoi(text);
  if (count < minimum)
    throw std::invalid_argument("iteration count out of range");
  return count;
}

bool enabled(const char *name) {
  const char *value = std::getenv(name);
  return value && std::string(value) == "1";
}

void checkRoutes(int64_t index, int64_t warmup, double elapsed) {
  std::ostringstream log;
  log << "YOLO_ITERATION index=" << index << " phase="
      << (index == 0 ? "cold" : index <= warmup ? "warmup" : "measured")
      << " inference_ms=" << elapsed << " worker=" << flint_mac_worker() << "\n";
  const FlintConvStats s = flint_take_stats();
  const bool cpu = enabled("CPU");
  log << "YOLO_IO planned=" << s.planned << " input_bytes=" << s.input_bytes
      << " constants_bytes=" << s.constant_bytes << " output_bytes=" << s.output_bytes
      << " sram_input_bytes=" << s.local_reads << " sram_output_bytes=" << s.local_writes
      << " device_silu=" << s.silu << "\n";
  auto report = [&](const char *name, const FlintKernelStats &k) {
    log << "YOLO_CONV kernel=" << name << " completed=" << k.device
        << " host=" << k.host << " wait_ms=" << k.wait_ms
        << " copy_sync_ms=" << k.copy_sync_ms
        << " host_ms=" << k.host_ms << " queue_ms=" << k.queue_ms << "\n";
  };
  report("1x1", s.conv1);
  report("3x3", s.conv3);
  report("6x6", s.stem);
  std::fputs(log.str().c_str(), stderr);
  auto matches = [](const FlintKernelStats &k, unsigned count, bool device) {
    return k.device == (device ? count : 0) && k.host == (device ? 0 : count);
  };
  if (!cpu && !enabled("FLINT_DISABLE_RESIDENCY") && !enabled("MYACCEL_DISABLE_BO_POOL") &&
      s.planned != 60)
    throw std::runtime_error("missing FLINT memory plan, benchmark rejected");
  if (s.other || s.silu != (cpu ? 0u : 49u) ||
      !matches(s.conv1, 42, !cpu) || !matches(s.conv3, 17, !cpu) ||
      !matches(s.stem, 1, !cpu))
    throw std::runtime_error("unexpected YOLOv5n routing, benchmark rejected");
}

void reportBenchmark(double cold, int64_t warmup, std::vector<double> &times,
    double wall, bool async) {
  std::sort(times.begin(), times.end());
  const size_t n = times.size();
  const double median = (times[(n - 1) / 2] + times[n / 2]) / 2;
  const double p95 = times[(95 * n + 99) / 100 - 1]; // nearest rank
  const double mean = std::accumulate(times.begin(), times.end(), 0.0) / n;
  const char *profile = std::getenv("MYACCEL_PROFILE");
  std::cerr << "YOLO_BENCHMARK backend=" << (enabled("CPU") ? "cpu" : "fpga")
            << " profile=" << (profile && *profile && std::string(profile) != "0")
            << " cold_ms=" << cold << " warmup=" << warmup
            << " runs=" << n << " median_ms=" << median << " p95_ms=" << p95
            << " mean_ms=" << mean << " inflight=" << (async ? 2 : 1)
            << " wall_ms=" << wall << " fps=" << 1000.0 * n / wall << "\n";
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    const auto programStart = Clock::now();
    int64_t warmup = 0, runs = 0;
#ifdef FLINT_CONV_METRICS
    const bool async = argc == 6 && std::string(argv[3]) == "--async";
    if (argc == 6 && (async || std::string(argv[3]) == "--benchmark")) {
      warmup = iterationCount(argv[4], 0);
      runs = iterationCount(argv[5], async ? 2 : 1);
      if (async && enabled("CPU"))
        throw std::invalid_argument("--async requires FPGA inference");
#if FLINT_PROFILE_IR
      if (async)
        throw std::invalid_argument("--async requires ONNX_MLIR_PROFILE_IR=0");
#endif
    }
#endif
    if (argc > 3 && !runs) {
      std::cerr << "usage: " << argv[0]
                << " [input-f32-nchw.bin] [output-f32.bin]"
#ifdef FLINT_CONV_METRICS
                << " [--benchmark|--async WARMUP RUNS]"
#endif
                << "\n";
      return 2;
    }

    const auto inputLoadStart = Clock::now();
    std::vector<float> inputData = loadInput(argc >= 2 ? argv[1] : "");
    const auto inputLoadEnd = Clock::now();

    const auto inputSetupStart = Clock::now();
    TensorList inputs = makeInputs(inputData);
#ifdef FLINT_CONV_METRICS
    std::vector<float> otherData;
    TensorList otherInputs(nullptr, omTensorListDestroy);
    if (async) {
      otherData = inputData;
      otherInputs = makeInputs(otherData);
    }
#endif
    const auto inputSetupEnd = Clock::now();

    double cold = 0;
#ifdef FLINT_CONV_METRICS
    std::vector<double> times(runs);
#endif
    auto infer = [&](OMTensorList *in, TensorList &out, int64_t i) {
      out.reset();
      const auto start = Clock::now();
#ifdef FLINT_CONV_METRICS
      flint_begin_frame(0);
#endif
      out.reset(run_main_graph(in));
#ifdef FLINT_CONV_METRICS
      if (!flint_end_frame()) {
        // A failed consumer may have no valid host input. Discard the
        // complete frame before retrying, including any CPU branch results.
        out.reset();
        if (runs)
          throw std::runtime_error("resident graph failed, benchmark rejected");
        std::cerr << "Resident graph failed, replaying on CPU\n";
        flint_take_stats();
        flint_begin_frame(1);
        out.reset(run_main_graph(in));
        if (!flint_end_frame())
          throw std::runtime_error("CPU replay failed");
      }
#endif
      const double elapsed = milliseconds(start, Clock::now());
      if (i == 0)
        cold = elapsed;
#ifdef FLINT_CONV_METRICS
      if (i > warmup)
        times[i - warmup - 1] = elapsed;
      if (runs)
        checkRoutes(i, warmup, elapsed);
#endif
      checkedOutput(out.get());
    };

    TensorList outputs(nullptr, omTensorListDestroy);
    for (int64_t i = 0; i <= warmup; ++i) {
#ifdef FLINT_CONV_METRICS
      flint_set_mac_worker(async ? i % 2 : 0);
#endif
      infer(inputs.get(), outputs, i);
    }
#ifdef FLINT_CONV_METRICS
    double wall = 0;
    if (runs) {
      outputs.reset();
      // Each worker runs a whole graph in dependency order. Only independent
      // frames overlap, and a failed frame stops both workers.
      std::atomic<bool> stop{false};
      auto worker = [&](OMTensorList *in, int64_t first) {
        flint_set_mac_worker(first - 1);
        TensorList out(nullptr, omTensorListDestroy);
        try {
          for (int64_t i = first; i <= runs && !stop; i += async ? 2 : 1)
            infer(in, out, warmup + i);
        } catch (...) {
          stop = true;
          throw;
        }
        return out;
      };
      const auto start = Clock::now();
      std::future<TensorList> other;
      if (async)
        other = std::async(std::launch::async, worker, otherInputs.get(), 2);
      outputs = worker(inputs.get(), 1);
      if (async) {
        TensorList even = other.get();
        if (runs % 2 == 0)
          outputs = std::move(even);
      }
      wall = milliseconds(start, Clock::now());
    }
#endif
    OMTensor *output = omTensorListGetOmtByIndex(outputs.get(), 0);
    printShape(output);
    const float *values = static_cast<const float *>(omTensorGetDataPtr(output));

    const auto outputWriteStart = Clock::now();
    if (argc >= 3) {
      std::ofstream dump(argv[2], std::ios::binary);
      if (!dump)
        throw std::runtime_error("cannot open output file");
      dump.write(reinterpret_cast<const char *>(values),
          static_cast<std::streamsize>(omTensorGetNumElems(output) * sizeof(float)));
      dump.close();
      if (!dump)
        throw std::runtime_error("failed to write output");
    }
    const auto outputWriteEnd = Clock::now();

    const auto postprocessStart = Clock::now();
    const int64_t *shape = omTensorGetShape(output);
    const int64_t candidates = shape[1];
    const int64_t fields = shape[2];
    float bestScore = -std::numeric_limits<float>::infinity();
    int64_t bestCandidate = -1;
    int64_t bestClass = -1;
    for (int64_t i = 0; i < candidates; ++i) {
      const float *row = values + i * fields;
      const auto best = std::max_element(row + 5, row + fields);
      const float score = row[4] * *best;
      if (std::isfinite(score) && score > bestScore) {
        bestScore = score;
        bestCandidate = i;
        bestClass = best - (row + 5);
      }
    }

    if (bestCandidate < 0)
      throw std::runtime_error("model output contains no finite candidates");
    const float *box = values + bestCandidate * fields;
    std::cout << "best raw candidate: index=" << bestCandidate
              << " class=" << bestClass << " score=" << bestScore
              << " box_xywh=[" << box[0] << ", " << box[1] << ", "
              << box[2] << ", " << box[3] << "]\n";
    const auto postprocessEnd = Clock::now();
    if (omInstrumentPrint)
      omInstrumentPrint();
    outputs.reset();
    inputs.reset();
#ifdef FLINT_CONV_METRICS
    if (runs) {
      reportBenchmark(cold, warmup, times, wall, async);
      return 0;
    }
#endif
    const auto programEnd = Clock::now();
    std::cerr << "YOLO_PROFILE input_load="
              << milliseconds(inputLoadStart, inputLoadEnd)
              << " input_setup=" << milliseconds(inputSetupStart, inputSetupEnd)
              << " inference=" << cold
              << " output_write="
              << milliseconds(outputWriteStart, outputWriteEnd)
              << " postprocess="
              << milliseconds(postprocessStart, postprocessEnd)
              << " total=" << milliseconds(programStart, programEnd)
              << " ms\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
