#include "conv_metrics.h"
#include <pthread.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static FlintConvStats stats;

static FlintKernelStats *bucket(int kernel) {
  switch (kernel) {
  case 1: return &stats.conv1;
  case 3: return &stats.conv3;
  case 6: return &stats.stem;
  default: return NULL;
  }
}

void flint_record_device(int kernel, double wait_ms, double copy_sync_ms) {
  pthread_mutex_lock(&lock);
  FlintKernelStats *s = bucket(kernel);
  if (s) {
    ++s->device;
    s->wait_ms += wait_ms;
    s->copy_sync_ms += copy_sync_ms;
  } else {
    ++stats.other;
  }
  pthread_mutex_unlock(&lock);
}

void flint_record_host(int kernel, double elapsed_ms) {
  pthread_mutex_lock(&lock);
  FlintKernelStats *s = bucket(kernel);
  if (s) {
    ++s->host;
    s->host_ms += elapsed_ms;
  } else {
    ++stats.other;
  }
  pthread_mutex_unlock(&lock);
}

FlintConvStats flint_take_stats(void) {
  pthread_mutex_lock(&lock);
  FlintConvStats result = stats;
  stats = (FlintConvStats){0};
  pthread_mutex_unlock(&lock);
  return result;
}
