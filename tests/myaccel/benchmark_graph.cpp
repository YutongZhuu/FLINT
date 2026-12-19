// Tiny deterministic stand-in for the compiled graph. Exercise the driver's
// per-inference checks without a compiler installation, XRT or a board.
#include "conv_metrics.h"
#include "onnx-mlir/Runtime/OMTensorList.h"

#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

extern "C" OMTensorList *run_main_graph(OMTensorList *) {
  static int iteration = 0;
  const char *failure = std::getenv("TEST_FAILURE");
  const bool inject = ++iteration == 3 && failure;
  auto enabled = [](const char *name) {
    const char *value = std::getenv(name);
    return value && std::string(value) == "1";
  };
  const bool cpu = enabled("CPU");
  const bool stem = enabled("MYACCEL_ENABLE_6X6_STEM");
  for (int i = 0; i < 60; ++i) {
    const int kernel = i < 42 ? 1 : i < 59 ? 3 : 6;
    if (cpu || (kernel == 6 && !stem) ||
        (inject && (std::string(failure) == "all" ||
                    (std::string(failure) == "partial" && i == 0))))
      flint_record_host(kernel, 1.0);
    else
      flint_record_device(kernel, 2.0, 0.5);
  }

  static std::vector<float> predictions(25200 * 85);
  predictions[0] = static_cast<float>(iteration);
  if (inject && std::string(failure) == "nan")
    predictions.back() = std::numeric_limits<float>::quiet_NaN();
  int64_t shape[] = {1, 25200, 85};
  OMTensor *output = omTensorCreate(predictions.data(), shape, 3, ONNX_TYPE_FLOAT);
  return omTensorListCreate(&output, 1);
}
