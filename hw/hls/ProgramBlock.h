#ifndef FLINT_PROGRAM_BLOCK_H
#define FLINT_PROGRAM_BLOCK_H

#include "Npu.h"
#ifndef __SYNTHESIS__
#include <cassert>
#endif

#ifdef FLINT_MAC_TEST_IO
extern "C" {
extern uint64_t mac_words[4];
extern uint64_t program_beats[2];
}
#endif

namespace flint {
// Fetch the aligned beats covering a word range once. Unaligned first and
// last beats may contain neighboring records. Only the requested words are
// consumed. Pinned parameters bypass gmem0 and use the original SRAM port.
template<unsigned MaxWords>
struct ProgramBlock {
  static constexpr unsigned MaxBeats = (MaxWords + 2 * (ProgramLanes - 1)) / ProgramLanes;
  ProgramBeat data[MaxBeats];
  unsigned skip;
  int local;

  void load(const ProgramBeat *program, uint32_t word, unsigned count,
      int sramWord = -1, int counter = -1) {
#pragma HLS INLINE
#ifndef __SYNTHESIS__
    assert(count && count <= MaxWords);
#endif
    local = sramWord;
    skip = word % ProgramLanes;
    if (local >= 0)
      return;
    const unsigned first = word / ProgramLanes;
    const unsigned beats = (skip + count + ProgramLanes - 1) / ProgramLanes;
#ifdef FLINT_MAC_TEST_IO
    if (counter >= 0)
      mac_words[counter] += count;
    if (first + beats > program_beats[1])
      program_beats[1] = first + beats;
#else
    (void)counter;
#endif
  ReadProgram:
    for (unsigned i = 0; i < beats; ++i) {
#pragma HLS PIPELINE II=1
      data[i] = program[first + i];
#ifdef FLINT_MAC_TEST_IO
      ++program_beats[0];
#endif
    }
  }

  uint32_t word(unsigned index) const {
#pragma HLS INLINE
    const unsigned pos = skip + index;
    const ProgramBeat &beat = data[pos / ProgramLanes];
    const unsigned lane = pos % ProgramLanes;
#if defined(__SYNTHESIS__) || defined(FLINT_VITIS_COSIM)
    return (uint32_t)(beat >> (32 * lane));
#else
    return beat.words[lane];
#endif
  }

  uint32_t parameter(const uint32_t *sram, unsigned index) const {
#pragma HLS INLINE
    return local >= 0 ? sram[local + index] : word(index);
  }
};
} // namespace flint
#endif
