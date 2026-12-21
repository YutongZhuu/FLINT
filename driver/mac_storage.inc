// Included in the staged MyAccelXrt.cpp after ReusableBo. All access is
// serialized by the owning compute unit's mutex through completion/readback.
struct MacStorage {
  struct Constants {
    ReusableBo weights, bias;
    const void *w = nullptr, *b = nullptr, *lut = nullptr;
    size_t weightBytes = 0, biasBytes = 0;
  };
  struct Value {
    int offset;
    size_t bytes;
    int remaining;
    bool onDevice;
    unsigned ready;
  };
  std::map<int, Constants> constants;
  std::map<int, ReusableBo> activations;
  std::map<int, Value> live;
  uint64_t frame = 0;

  void reserve(int id, int offset, size_t bytes, int readers, bool onDevice,
      unsigned ready = 3) {
    if (offset >= 0)
      for (const auto &entry : live) {
        const Value &v = entry.second;
        if (v.offset >= 0 && size_t(offset) < v.offset + v.bytes / 4 &&
            size_t(v.offset) < offset + bytes / 4)
          throw std::runtime_error("overlapping live MAC activations");
      }
    if (readers < 1 || !live.emplace(id, Value{offset, bytes, readers, onDevice, ready}).second)
      throw std::runtime_error("invalid MAC tensor lifetime");
  }
};

struct MacTransfer {
  ReusableBo *input, *weight, *bias, *output;
  MacStorage::Constants *constants = nullptr;
  bool upload = true, readback = true;
  int src = -1, dst = -1, stage = 0;
  size_t outputBytes;
  uint32_t outputBase = 0;

  MacTransfer(KernelBufferPool &pool, MacStorage &storage, xrt::kernel &kernel,
      size_t xBytes, size_t yBytes)
      : input(&pool.input), weight(&pool.weight), bias(&pool.bias),
        output(&pool.output), outputBytes(yBytes) {
    const int32_t *p = flint_plan();
    if (!p)
      return;
    if (storage.frame != flint_frame_id()) {
      storage.live.clear();
      storage.frame = flint_frame_id();
    }
    src = p[MAC_SRC];
    dst = p[MAC_DST];
    if (!flint_mac_layout(src, xBytes / 4, dst, yBytes / 4, 0) ||
        (dst >= 0 && (p[MAC_READBACK] || !p[MAC_USERS])) ||
        (!p[MAC_READBACK] && !p[MAC_USERS]))
      throw std::runtime_error("invalid MAC memory plan");

    constants = &storage.constants[p[MAC_LAYER]];
    weight = &constants->weights;
    bias = &constants->bias;
    const int x = p[MAC_INPUT], y = p[MAC_OUTPUT];
    if (!storage.live.count(x)) {
      if (p[MAC_PRODUCED])
        throw std::runtime_error("MAC producer missing in this frame");
      storage.reserve(x, src, xBytes, p[MAC_READERS], false);
    }
    auto &value = storage.live.at(x);
    if (value.offset != src || value.bytes != xBytes || value.ready != 3)
      throw std::runtime_error("MAC consumer disagrees with producer");
    upload = !value.onDevice;
    stage = upload && src >= 0;
    if (src < 0 && (p[MAC_PRODUCED] || p[MAC_READERS] > 1))
      input = &storage.activations[x];

    // When ports have incompatible BO groups, take the explicit host path.
    const bool forward = dst >= 0 || kernel.group_id(0) == kernel.group_id(3);
    readback = p[MAC_READBACK] || !forward;
    const unsigned part = p[MAC_PART];
    if (part) {
      // Bits 0 and 1 denote the two equal channel ranges. Either branch
      // can finish first. No consumer may observe a partial tensor.
      if (part > 2 || dst >= 0 || p[MAC_READBACK] || !p[MAC_USERS] || y == x)
        throw std::runtime_error("invalid MAC output slice");
      if (!storage.live.count(y))
        storage.reserve(y, -1, 2 * yBytes, p[MAC_USERS], forward, 0);
      auto &joined = storage.live.at(y);
      if (joined.bytes != 2 * yBytes || joined.remaining != p[MAC_USERS] ||
          joined.onDevice != forward || (joined.ready & part))
        throw std::runtime_error("inconsistent MAC output slices");
      joined.ready |= part;
      flint_set_join_forwarding(forward);
      if (forward) {
        outputBytes = 2 * yBytes;
        outputBase = (part - 1) * (yBytes / 4);
      }
    } else if (p[MAC_USERS]) {
      storage.reserve(y, dst, yBytes, p[MAC_USERS], forward);
    }
    if (p[MAC_USERS] && dst < 0 && forward)
      output = &storage.activations[y];
    // The slot remains locked until all accesses finish. A failed call
    // invalidates the entire frame, so it can never publish these tags.
    value.onDevice = true;
    if (--value.remaining == 0)
      storage.live.erase(x);
  }
};
