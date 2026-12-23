// One FLNT v1 program per launch. Commands execute in order on the same
// arena and private SRAM. Only the constant prefix may survive a new frame.
#include "MacCore.h"
#include "Npu.h"
#include "NpuVectors.h"

#ifdef FLINT_MAC_TEST_IO
extern "C" {
uint64_t mac_words[4] = {};
uint64_t mac_iterations = 0, mac_stripes = 0, mac_bubbles = 0;
// Input words, windows, requantized words, output words and local commits.
uint64_t mac_stages[5] = {}, mac_batches = 0;
// Total wide reads and the exclusive upper bound of their beat indices.
uint64_t program_beats[2] = {};
}
#endif

namespace flint {
static_assert(FLINT_NPU_KIB > 0 && FLINT_NPU_KIB <= 4096, "unsupported SRAM size");
constexpr uint32_t Capacity = FLINT_NPU_KIB * 1024;

static Error convolution(const Command &cmd, const Header &header,
    const ProgramBeat *program, uint32_t params, int local, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  ProgramBlock<5> record;
  record.load(program, params, 5, local, 2);
  uint32_t meta[5];
#pragma HLS ARRAY_PARTITION variable=meta complete
  for (int i = 0; i < 5; ++i) {
#pragma HLS PIPELINE II=1
    meta[i] = record.parameter(sram, i);
  }
  const int32_t xz = (int32_t)meta[0], wz = (int32_t)meta[1], yz = (int32_t)meta[2];
  const uint32_t silu = meta[3], multiplier = meta[4];
  const uint32_t weights = cmd.c * cmd.m * cmd.k * cmd.k;
  if (xz < -128 || xz > 127 || wz < -128 || wz > 127 || yz < -128 || yz > 127 ||
      silu > 1 || !flint_int8::isPositiveNormalMultiplier(multiplier) ||
      !cmd.parametersFit(header, 20 + weights + 4 * cmd.m + silu * 256))
    return BadParameters;

  const Region x = cmd.input(), y = cmd.output();
  const uint32_t bias = 5 + weights / 4;
  const int src = x.local() ? (int)x.word() : -1;
  const int dst = y.local() ? (int)y.word() : -1;
  runMac(arena + (x.local() ? 0 : x.word()), program, params + 5, params + bias, arena,
      cmd.c, cmd.h, cmd.w, cmd.m, cmd.oh, cmd.ow, cmd.k, cmd.left, cmd.top,
      cmd.stride, xz, wz, multiplier, yz, src, dst, silu,
      y.local() ? 0 : y.word(), sram, local < 0 ? -1 : local + 5,
      local < 0 ? -1 : local + (int)bias);
  return Success;
}

static Error execute(const Command &cmd, const Header &header,
    const ProgramBeat *program, uint32_t *arena, uint32_t *sram) {
#pragma HLS INLINE off
  const Error valid = cmd.validate(header);
  if (valid != Success)
    return valid;
  const int local = cmd.params < header.pinned ?
      (int)((header.available() + cmd.params) / 4) : -1;
  const uint32_t params = header.data() + cmd.params / 4;
  switch (cmd.op) {
  case Load:
  case Store:
  case Copy:
    transfer(cmd, arena, sram);
    break;
  case Conv:
    return convolution(cmd, header, program, params, local, arena, sram);
  case Map:
  case Add:
    return lookup(cmd, program, params, local, arena, sram);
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

template<unsigned Words>
static void readRecord(const ProgramBeat *program, uint32_t start, uint32_t *raw) {
#pragma HLS INLINE
  ProgramBlock<Words> block;
  block.load(program, start, Words);
  for (unsigned i = 0; i < Words; ++i) {
#pragma HLS PIPELINE II=1
    raw[i] = block.word(i);
  }
}

static Error dispatch(const ProgramBeat *program, uint32_t *arena, uint32_t *sram,
    uint32_t bytes, uint32_t arenaBytes, uint64_t tag, uint32_t &pc, uint32_t &filled) {
#pragma HLS INLINE off
  if (bytes < 32)
    return BadHeader;
  uint32_t raw[16];
#pragma HLS ARRAY_PARTITION variable=raw complete
  readRecord<8>(program, 0, raw);
  const Header header = decodeHeader(raw);
  if (!header.valid(bytes, arenaBytes, Capacity))
    return BadHeader;
  Region io[MaxOutputs + 1];
  for (unsigned i = 0; i <= header.outputs; ++i) {
    readRecord<4>(program, 8 + 4 * i, raw);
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
  if (!warm) {
    const uint32_t words = header.pinned / 4;
    constexpr unsigned Chunk = 64 * ProgramLanes;
  PinWeights:
    for (uint32_t start = 0; start < words; start += Chunk) {
      const unsigned count = words - start < Chunk ? words - start : Chunk;
      ProgramBlock<Chunk> block;
      block.load(program, header.data() + start, count, -1, 2);
      for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
        sram[header.available() / 4 + start + i] = block.word(i);
      }
    }
    filled = header.pinned;
  }
Commands:
  for (uint32_t index = 0; index < header.commands; ++index) {
    readRecord<16>(program, header.code() + 16 * index, raw);
    const Command cmd = decodeCommand(raw);
    const Error error = execute(cmd, header, program, arena, sram);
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

extern "C" void flint_npu(const flint::ProgramBeat *program, uint32_t *arena,
    uint32_t *status, uint32_t program_bytes, uint32_t arena_bytes, uint64_t tag) {
#ifdef FLINT_VITIS_COSIM
// Match the test bench allocations so the RTL adapters can marshal pointers.
#pragma HLS INTERFACE m_axi port=program offset=slave bundle=gmem0 depth=256 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=arena offset=slave bundle=gmem1 depth=8192 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS INTERFACE m_axi port=status offset=slave bundle=gmem2 depth=4
#else
#pragma HLS INTERFACE m_axi port=program offset=slave bundle=gmem0 max_read_burst_length=64 num_read_outstanding=16
#pragma HLS INTERFACE m_axi port=arena offset=slave bundle=gmem1 max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS INTERFACE m_axi port=status offset=slave bundle=gmem2
#endif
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
