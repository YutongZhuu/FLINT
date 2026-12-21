#ifndef FLINT_CONV_METRICS_H
#define FLINT_CONV_METRICS_H

#include "mac_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  unsigned device, host;
  double wait_ms, copy_sync_ms, host_ms, queue_ms;
} FlintKernelStats;

typedef struct {
  FlintKernelStats conv1, conv3, stem;
  unsigned other;
  uint64_t input_bytes, constant_bytes, output_bytes, local_reads, local_writes;
  unsigned planned, silu;
} FlintConvStats;

// Zero-based CU affinity belongs to the graph caller, across frames.
void flint_set_mac_worker(unsigned index);
unsigned flint_mac_worker(void);

void flint_record_io(uint64_t input, uint64_t constants, uint64_t output,
    uint64_t local_reads, uint64_t local_writes);
void flint_record_device(
    int kernel, double wait_ms, double copy_sync_ms, double queue_ms);
void flint_record_host(int kernel, double elapsed_ms);
// Return and reset only the calling graph worker's counters.
FlintConvStats flint_take_stats(void);

#ifdef __cplusplus
}
#endif
#endif
