#ifndef FLINT_CONV_METRICS_H
#define FLINT_CONV_METRICS_H

#ifdef __cplusplus
extern "C" {
#endif

// One synchronous graph invocation can use multiple OpenMP workers.
typedef struct {
  unsigned device, host;
  double wait_ms, copy_sync_ms, host_ms;
} FlintKernelStats;

typedef struct {
  FlintKernelStats conv1, conv3, stem;
  unsigned other;
} FlintConvStats;

void flint_record_device(int kernel, double wait_ms, double copy_sync_ms);
void flint_record_host(int kernel, double elapsed_ms);
FlintConvStats flint_take_stats(void);

#ifdef __cplusplus
}
#endif
#endif
