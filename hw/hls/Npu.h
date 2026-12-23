#ifndef FLINT_NPU_H
#define FLINT_NPU_H

#include <stdint.h>
#if defined(__SYNTHESIS__) || defined(FLINT_VITIS_COSIM)
#include <ap_int.h>
#endif

#define FLINT_LINE_DEPTH 1024

#ifndef FLINT_NPU_KIB
#define FLINT_NPU_KIB 256
#endif

// FLNT v1. Byte addresses in descriptors, 32-bit word offsets in the engine.
// These definitions and guards are shared by HLS and the XRT launcher.
namespace flint {
// Only gmem0 is wide. The program file and all offsets still use FLNT v1.
constexpr unsigned ProgramLanes = 8;
#if defined(__SYNTHESIS__) || defined(FLINT_VITIS_COSIM)
using ProgramBeat = ap_uint<32 * ProgramLanes>;
#else
struct ProgramBeat {
  uint32_t words[ProgramLanes];
};
static_assert(sizeof(ProgramBeat) == 32, "program beat size");
#endif

constexpr uint32_t Magic = 0x544e4c46;
constexpr uint32_t Local = 0x80000000U;
constexpr uint32_t MaxOutputs = 16;
constexpr uint32_t MaxWidth = 1024;
constexpr uint32_t NoCommand = 0xffffffffU;
constexpr uint64_t Reload = 1ULL << 63;

enum Opcode { Load = 1, Store, Copy, Conv, Map, Add, MaxPool, Resize, Detect };
// Detect is a launcher-only terminal 1x1. b is the first accepted code
// (raw INT8 + 128). A 32-bit candidate count precedes the records.
// Each record holds a 16-bit anchor index, class ID, objectness,
// x, y, w, h and winning class logit, followed by three zero bytes.
constexpr unsigned CandidateBytes = 12;
enum Error { Success, BadHeader, BadIO, BadOpcode, BadGeometry, BadAddress,
             BadParameters, BadOverlap };

struct Header {
  uint32_t magic, version, sram, ddr, outputs, commands, constants, pinned;

  uint32_t code() const { return 8 + 4 * (outputs + 1); }
  uint32_t data() const { return code() + 16 * commands; }
  uint32_t available() const { return sram - pinned; }

  bool valid(uint32_t bytes, uint32_t arena, uint32_t capacity) const {
    return magic == Magic && version == 1 && outputs && outputs <= MaxOutputs &&
        commands && sram <= capacity && pinned <= sram && pinned <= constants &&
        ddr && ddr <= arena && ddr < Local && !((sram | ddr | pinned | constants) & 3) &&
        4ULL * code() + 64ULL * commands + constants == bytes;
  }
};

struct Region {
  uint32_t address, c, h, w;
  bool local() const { return (address & Local) != 0; }
  uint32_t offset() const { return address & ~Local; }
  uint32_t word() const { return offset() / 4; }
  uint32_t plane() const { return h * w; }
  uint32_t size() const { return c * plane(); }

  bool fits(const Header &header, uint32_t pitch = 0) const {
    const uint32_t capacity = local() ? header.available() : header.ddr;
    const uint32_t step = pitch ? pitch : plane();
    return c && c <= 65535 && h && h <= 65535 && w && w <= 65535 &&
        !((address | step | plane()) & 3) && step >= plane() &&
        (uint64_t)offset() + (uint64_t)(c - 1) * step + plane() <= capacity;
  }

  // fits() bounds each operand before overlap is tested.
  uint32_t end(uint32_t pitch) const {
    return offset() + (c - 1) * (pitch ? pitch : plane()) + plane();
  }
  bool overlaps(const Region &other, uint32_t pitch = 0, uint32_t otherPitch = 0) const {
    return local() == other.local() && offset() < other.end(otherPitch) &&
        other.offset() < end(pitch);
  }
};

struct Command {
  uint32_t op, a, dst, c, h, w, b, m, oh, ow, k, stride, left, top, params, pitch;
  Region input() const { return {a, c, h, w}; }
  Region second() const { return {b, c, h, w}; }
  uint32_t dstPitch() const { return op == Copy || op == Store ? b : 0; }
  Region output() const {
    if (op == Conv || op == Detect)
      return {dst, m, oh, ow};
    if (op == Resize)
      return {dst, c, 2 * h, 2 * w};
    return {dst, c, h, w};
  }
  bool parametersFit(const Header &header, uint32_t bytes) const {
    const uint32_t limit = params < header.pinned ? header.pinned : header.constants;
    return !(params & 3) && params <= limit && bytes <= limit - params;
  }
  // Called after fits() has bounded both packed tensors. Limit the line
  // store and the signed indexing arithmetic used by the MAC datapath.
  bool macShape() const {
    if (c > 512 || h > 32767 || w > 32767 || oh > 32767 || ow > 32767 ||
        stride < 1 || stride > 2 || left >= k || top >= k)
      return false;
    if (k == 1)
      return c % 4 == 0 && h == oh && w == ow && stride == 1;
    if (k != 3 && k != 6)
      return false;
    if (w % 4 || ow % 4 || (oh - 1) * stride >= h + top ||
        (ow - 1) * stride >= w + left || (oh - 1) * stride + k < h + top)
      return false;
    const uint32_t pitch = (w + 7) / 8;
    if (k == 3)
      return c <= 128 && c % 4 == 0 && 3 * (c / 4) * pitch <= FLINT_LINE_DEPTH;
    return c <= 4 && 3 * c * pitch <= FLINT_LINE_DEPTH;
  }
  Error validate(const Header &header) const {
    if (op < Load || op > Detect)
      return BadOpcode;
    const bool conv = op == Conv || op == Detect;
    if ((op != Detect && op != Add && op != Copy && op != Store && b) ||
        (op != Load && op != Copy && pitch) ||
        (!conv && op != Add && op != Map && params) ||
        (!conv && (m | oh | ow | k | stride | left | top)))
      return BadGeometry;
    const Region x = input(), y = output();
    if (!x.fits(header, pitch) || !y.fits(header, dstPitch()) ||
        (op == Add && !second().fits(header)))
      return BadAddress;
    if (x.overlaps(y, pitch, dstPitch()) || (op == Add && second().overlaps(y)))
      return BadOverlap;
    if ((op == Load && (x.local() || !y.local())) ||
        (op == Store && (!x.local() || y.local())) ||
        (op == Copy && x.local() != y.local()))
      return BadAddress;
    if ((op == MaxPool || op == Resize) && (w > MaxWidth || w % 4))
      return BadGeometry;
    if (conv) {
      // All 255 channels fit one weight block. Each anchor index must
      // fit 16 bits even when all three anchors at every pixel pass.
      if (op == Detect && (y.local() || m != 255 || k != 1 || b > 256 || y.plane() > 65535 / 3))
        return BadGeometry;
      if (!macShape())
        return BadGeometry;
      if (!parametersFit(header, 20))
        return BadParameters;
    }
    if ((op == Add && !parametersFit(header, 1032)) ||
        (op == Map && !parametersFit(header, 256)))
      return BadParameters;
    return Success;
  }
};

inline Header decodeHeader(const uint32_t *p) {
  return {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
}
inline Region decodeRegion(const uint32_t *p) {
  return {p[0], p[1], p[2], p[3]};
}
inline Command decodeCommand(const uint32_t *p) {
  return {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
          p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]};
}
} // namespace flint

// status[0..3] = error code, failing PC or completed count, bytes pinned
// this launch, physical SRAM bytes. Reload forces a fill and publishes the
// low 63 bits on success. A zero tag disables reuse.
// The backing allocation must cover the final 32-byte beat. program_bytes
// is the exact FLNT length, excluding transport padding.
extern "C" void flint_npu(const flint::ProgramBeat *program, uint32_t *arena,
    uint32_t *status, uint32_t program_bytes, uint32_t arena_bytes, uint64_t tag);

#endif
