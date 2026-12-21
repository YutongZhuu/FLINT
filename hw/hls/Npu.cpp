// One FLNT v1 program per launch. Commands execute in order on the same
// arena and private SRAM. Only the constant prefix may survive a new frame.
#include "MacCore.h"
#include "Npu.h"
#include "NpuVectors.h"

namespace flint {
static_assert(FLINT_NPU_KIB > 0 && FLINT_NPU_KIB <= 4096, "unsupported SRAM size");
constexpr uint32_t Capacity = FLINT_NPU_KIB * 1024;

static Error convolution(const Command &cmd, const Header &header,
    const uint32_t *params, int local, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  uint32_t meta[5];
#pragma HLS ARRAY_PARTITION variable=meta complete
  for (int i = 0; i < 5; ++i) {
#pragma HLS PIPELINE II=1
    meta[i] = parameterWord(params, sram, local, i, 2);
  }
  const int32_t xz = (int32_t)meta[0], wz = (int32_t)meta[1], yz = (int32_t)meta[2];
  const uint32_t silu = meta[3], multiplier = meta[4];
  const uint32_t weights = cmd.c * cmd.m * cmd.k * cmd.k;
  if (xz < -128 || xz > 127 || wz < -128 || wz > 127 || yz < -128 || yz > 127 ||
      silu > 1 || !myaccel_int8::isPositiveNormalMultiplier(multiplier) ||
      !cmd.parametersFit(header, 20 + weights + 4 * cmd.m + silu * 256))
    return BadParameters;

  const Region x = cmd.input(), y = cmd.output();
  const uint32_t bias = 5 + weights / 4;
  const int src = x.local() ? (int)x.word() : -1;
  const int dst = y.local() ? (int)y.word() : -1;
  runMac(arena + (x.local() ? 0 : x.word()), params + 5, params + bias, arena,
      1, cmd.c, cmd.h, cmd.w, cmd.m, cmd.oh, cmd.ow, cmd.k, cmd.left, cmd.top,
      cmd.stride, cmd.stride, xz, wz, multiplier, yz, src, dst, 0, silu,
      y.local() ? 0 : y.word(), sram, local < 0 ? -1 : local + 5,
      local < 0 ? -1 : local + (int)bias);
  return Success;
}

static Error execute(const Command &cmd, const Header &header,
    const uint32_t *constants, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const Error valid = cmd.validate(header);
  if (valid != Success)
    return valid;
  const int local = cmd.params < header.pinned ?
      (int)((header.available() + cmd.params) / 4) : -1;
  switch (cmd.op) {
  case Load:
  case Store:
  case Copy:
    transfer(cmd, arena, sram);
    break;
  case Conv:
    return convolution(cmd, header, constants + cmd.params / 4, local, arena, sram);
  case Map:
  case Add:
    return lookup(cmd, constants + cmd.params / 4, local, arena, sram);
  case MaxPool:
    maxPool(cmd, arena, sram);
    break;
  case Resize:
    resize(cmd, arena, sram);
    break;
  default:
    return BadOpcode;
  }
  return Success;
}

static Error dispatch(const uint32_t *program, uint32_t *arena, uint32_t *sram,
    uint32_t bytes, uint32_t arenaBytes, uint64_t tag, uint32_t &pc, uint32_t &filled) {
#pragma HLS INLINE off
  if (bytes < 32)
    return BadHeader;
  uint32_t raw[16];
#pragma HLS ARRAY_PARTITION variable=raw complete
  for (int i = 0; i < 8; ++i)
    raw[i] = program[i];
  const Header header = decodeHeader(raw);
  if (!header.valid(bytes, arenaBytes, Capacity))
    return BadHeader;
  Region io[MaxOutputs + 1];
  for (unsigned i = 0; i <= header.outputs; ++i) {
    for (int j = 0; j < 4; ++j)
      raw[j] = program[8 + 4 * i + j];
    const Region region = decodeRegion(raw);
    if (region.local() || !region.fits(header))
      return BadIO;
    for (unsigned j = 0; j < i; ++j)
      if (region.overlaps(io[j]))
        return BadIO;
    io[i] = region;
  }

  // A tag identifies immutable program bytes for this CU. Invalidate the
  // tag before any writes, including launches without pinned weights.
  static uint64_t lastTag = 0;
  static uint32_t lastPinned = 0, lastCapacity = 0;
#pragma HLS RESET variable=lastTag
  const bool warm = tag && tag == lastTag && header.pinned == lastPinned &&
      header.sram == lastCapacity;
  lastTag = 0;
  const uint32_t *constants = program + header.data();
  if (!warm) {
  PinWeights:
    for (uint32_t i = 0; i < header.pinned / 4; ++i) {
#pragma HLS PIPELINE II=1
      sram[header.available() / 4 + i] = constants[i];
#ifdef FLINT_MAC_TEST_IO
      ++mac_words[2];
#endif
    }
    filled = header.pinned;
  }
Commands:
  for (uint32_t index = 0; index < header.commands; ++index) {
  Fetch:
    for (int i = 0; i < 16; ++i) {
#pragma HLS PIPELINE II=1
      raw[i] = program[header.code() + 16 * index + i];
    }
    const Command cmd = decodeCommand(raw);
    const Error error = execute(cmd, header, constants, arena, sram);
    if (error != Success) {
      pc = index;
      return error;
    }
  }
  pc = header.commands;
  lastPinned = header.pinned;
  lastCapacity = header.sram;
  lastTag = tag & ~Reload;
  return Success;
}
} // namespace flint

extern "C" void flint_npu(const uint32_t *program, uint32_t *arena,
    uint32_t *status, uint32_t program_bytes, uint32_t arena_bytes, uint64_t tag) {
#pragma HLS INTERFACE m_axi port=program offset=slave bundle=gmem0 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=arena offset=slave bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS INTERFACE m_axi port=status offset=slave bundle=gmem2
#pragma HLS INTERFACE s_axilite port=program bundle=control
#pragma HLS INTERFACE s_axilite port=arena bundle=control
#pragma HLS INTERFACE s_axilite port=status bundle=control
#pragma HLS INTERFACE s_axilite port=program_bytes bundle=control
#pragma HLS INTERFACE s_axilite port=arena_bytes bundle=control
#pragma HLS INTERFACE s_axilite port=tag bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
  static uint32_t sram[flint::Capacity / 4];
#pragma HLS BIND_STORAGE variable=sram type=ram_1p impl=uram
#pragma HLS RESET variable=sram off
  uint32_t pc = flint::NoCommand, filled = 0;
  const flint::Error error = flint::dispatch(program, arena, sram, program_bytes,
      arena_bytes, tag, pc, filled);
  status[0] = error;
  status[1] = pc;
  status[2] = filled;
  status[3] = flint::Capacity;
}
