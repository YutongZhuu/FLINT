#pragma once
#include "xrt_device.h"
#include <cstdint>
#include <vector>

enum syncdir { XCL_BO_SYNC_BO_TO_DEVICE, XCL_BO_SYNC_BO_FROM_DEVICE };

namespace xrt {
// Separate storage makes missed syncs observable in native replays.
struct bo {
  std::vector<uint32_t> host, fpga;
  bo(device &, size_t bytes, int) : host(bytes / 4), fpga(bytes / 4) {
    assert(bytes % 4 == 0);
  }
  void write(const void *src, size_t n, size_t off) {
    assert(off + n <= host.size() * 4);
    std::memcpy(reinterpret_cast<uint8_t *>(host.data()) + off, src, n);
  }
  void read(void *dst, size_t n, size_t off) {
    assert(!off && n <= host.size() * 4);
    std::memcpy(dst, host.data(), n);
  }
  void sync(syncdir dir, size_t n = 0, size_t off = 0) {
    if (!n)
      n = host.size() * 4;
    assert(!off && n <= host.size() * 4);
    if (dir == XCL_BO_SYNC_BO_TO_DEVICE)
      std::memcpy(fpga.data(), host.data(), n);
    else
      std::memcpy(host.data(), fpga.data(), n);
  }
};
}
