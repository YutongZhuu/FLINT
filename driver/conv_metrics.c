#include "conv_metrics.h"
#include <stddef.h>

// MyAccel records on the graph caller, outside the OpenMP compute loops.
static _Thread_local FlintConvStats stats;
static _Thread_local unsigned mac_worker;

void flint_set_mac_worker(unsigned index) { mac_worker = index; }
unsigned flint_mac_worker(void) { return mac_worker; }

static FlintKernelStats *bucket(int kernel) {
  switch (kernel) {
  case 1: return &stats.conv1;
  case 3: return &stats.conv3;
  case 6: return &stats.stem;
  default: return NULL;
  }
}

void flint_record_device(
    int kernel, double wait_ms, double copy_sync_ms, double queue_ms) {
  FlintKernelStats *s = bucket(kernel);
  if (s) {
    ++s->device;
    s->wait_ms += wait_ms;
    s->copy_sync_ms += copy_sync_ms;
    s->queue_ms += queue_ms;
  } else {
    ++stats.other;
  }
}

void flint_record_host(int kernel, double elapsed_ms) {
  FlintKernelStats *s = bucket(kernel);
  if (s) {
    ++s->host;
    s->host_ms += elapsed_ms;
  } else {
    ++stats.other;
  }
}

FlintConvStats flint_take_stats(void) {
  FlintConvStats result = stats;
  stats = (FlintConvStats){0};
  return result;
}
