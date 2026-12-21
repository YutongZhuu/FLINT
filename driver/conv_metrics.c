#include "conv_metrics.h"
#include <stddef.h>
#include <stdatomic.h>

// MyAccel records on the graph caller, outside the OpenMP compute loops.
static _Thread_local FlintConvStats stats;
static _Thread_local unsigned mac_worker;

void flint_set_mac_worker(unsigned index) { mac_worker = index; }
unsigned flint_mac_worker(void) { return mac_worker; }

static atomic_uint_fast64_t next_id;
static _Thread_local uint64_t frame_id;
static _Thread_local int failed, cpu;
static _Thread_local const int32_t *plan;
static _Thread_local const int8_t *silu;
static _Thread_local int forward_joins;

void flint_begin_frame(int force_cpu) {
  frame_id = atomic_fetch_add_explicit(&next_id, 1, memory_order_relaxed) + 1;
  cpu = force_cpu;
  failed = 0;
  forward_joins = 0;
  flint_set_plan(NULL, 0);
}

int flint_end_frame(void) {
  frame_id = 0;
  cpu = 0;
  forward_joins = 0;
  flint_set_plan(NULL, 0);
  const int ok = !failed;
  failed = 0;
  return ok;
}

uint64_t flint_frame_id(void) { return frame_id; }
int flint_frame_cpu(void) { return cpu; }
int flint_frame_failed(void) { return failed; }
void flint_fail_frame(void) { failed = 1; }
void flint_set_plan(const int32_t *value, int residency) {
  plan = residency ? value : NULL;
  silu = value && value[MAC_SILU] ? (const int8_t *)(value + MAC_FIELDS) : NULL;
}
const int32_t *flint_plan(void) { return plan; }
const int8_t *flint_silu(void) { return silu; }
void flint_set_join_forwarding(int enabled) { forward_joins = enabled; }
int flint_join_forwarding(void) { return forward_joins; }

void flint_record_io(uint64_t input, uint64_t constants, uint64_t output,
    uint64_t local_reads, uint64_t local_writes) {
  stats.input_bytes += input;
  stats.constant_bytes += constants;
  stats.output_bytes += output;
  stats.local_reads += local_reads;
  stats.local_writes += local_writes;
  stats.planned += plan != NULL;
  stats.silu += silu != NULL;
}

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
