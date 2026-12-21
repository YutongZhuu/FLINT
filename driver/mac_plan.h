#ifndef FLINT_MAC_PLAN_H
#define FLINT_MAC_PLAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Positional INT32 initializer produced by scripts/yolo/plan_mac.py.
// IDs refer to graph values, never to reusable host buffer addresses.
enum {
  MAC_VERSION, MAC_LAYER, MAC_INPUT, MAC_OUTPUT, MAC_SRC, MAC_DST,
  MAC_READERS, MAC_USERS, MAC_PRODUCED, MAC_READBACK,
  MAC_LEFT, MAC_TOP, MAC_SH, MAC_SW, MAC_FIELDS
};
#define FLINT_PLAN_VERSION 2

void flint_begin_frame(int force_cpu);
int flint_end_frame(void);
uint64_t flint_frame_id(void);
int flint_frame_cpu(void);
int flint_frame_failed(void);
void flint_fail_frame(void);
void flint_set_plan(const int32_t *plan);
const int32_t *flint_plan(void);

#ifdef __cplusplus
}
#endif
#endif
