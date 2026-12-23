#pragma once
#define FLINT_MOCK_XRT 1
#include <cassert>
#include <cstdlib>
#include <cstring>

namespace xrt {
struct uuid {};
struct device {
  explicit device(int) {}
  uuid load_xclbin(const char *) { return {}; }
};
}
