#pragma once
#include "MacInt8.h"
#include "xrt_bo.h"
#include "conv_metrics.h"

enum ert_cmd_state {
  ERT_CMD_STATE_NEW, ERT_CMD_STATE_QUEUED, ERT_CMD_STATE_RUNNING,
  ERT_CMD_STATE_COMPLETED, ERT_CMD_STATE_ERROR, ERT_CMD_STATE_ABORT,
  ERT_CMD_STATE_SUBMITTED, ERT_CMD_STATE_TIMEOUT, ERT_CMD_STATE_NORESPONSE,
  ERT_CMD_STATE_SKERROR, ERT_CMD_STATE_SKCRASHED
};

namespace xrt {
struct run {
  ert_cmd_state wait(unsigned) {
    return getenv("TEST_MAC_FAILURE") ? ERT_CMD_STATE_ERROR : ERT_CMD_STATE_COMPLETED;
  }
  ert_cmd_state abort() { return ERT_CMD_STATE_ABORT; }
};

struct kernel {
  unsigned worker;
  kernel(device &, uuid, const char *name) : worker(strcmp(name, FLINT_MAC_CU1) != 0) {
    assert(!worker || !strcmp(name, FLINT_MAC_CU2));
  }
  int group_id(int i) const { return getenv("TEST_SEPARATE_BANKS") ? i : 0; }
  template<typename... A>
  run operator()(bo &x, bo &w, bo &b, bo &y, A... args) {
    assert(worker == flint_mac_worker());
    if constexpr (sizeof...(A) == 19)
      mac_i8(x.fpga.data(), w.fpga.data(), (int32_t *)b.fpga.data(),
          y.fpga.data(), args...);
    else
      std::abort(); // This fixture only supports the INT8 ABI.
    return {};
  }
};
}
