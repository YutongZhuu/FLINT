// Included in the staged MyConv.c after my_conv_qdq_i8. ONNX-MLIR custom
// calls put the destination first and may append node/domain attributes.
void flint_conv_i8(OMTensor *y, const OMTensor *x, const OMTensor *xs,
    const OMTensor *xz, const OMTensor *w, const OMTensor *ws,
    const OMTensor *wz, const OMTensor *b, const OMTensor *bs,
    const OMTensor *bz, const OMTensor *ys, const OMTensor *yz,
    const OMTensor *metadata, ...) {
  const int32_t *p = (const int32_t *)omTensorGetDataPtr(metadata);
  if (!p || omTensorGetDataType(metadata) != ONNX_TYPE_INT32 ||
      omTensorGetNumElems(metadata) < MAC_FIELDS || p[MAC_VERSION] != FLINT_PLAN_VERSION ||
      (p[MAC_SILU] != 0 && p[MAC_SILU] != 1) ||
      omTensorGetNumElems(metadata) != MAC_FIELDS + p[MAC_SILU] * FLINT_LUT_WORDS) {
    fprintf(stderr, "Invalid FLINT memory plan. Recompile the model and runtime together.\n");
    abort();
  }
  if (flint_frame_failed()) {
    memset(omTensorGetDataPtr(y), 0, omTensorGetNumElems(y));
    return;
  }
  // Unmanaged callers and diagnostic runs always materialize host tensors.
  const int residency = flint_frame_id() && !force_cpu_requested() &&
      !env_flag_enabled("MYACCEL_DISABLE_BO_POOL") &&
      !env_flag_enabled("FLINT_DISABLE_RESIDENCY");
  flint_set_plan(p, residency);
  my_conv_qdq_i8(y, x, xs, xz, w, ws, wz, b, bs, bz, ys, yz, 1, 1, 1,
      p[MAC_LEFT], p[MAC_TOP], p[MAC_SH], p[MAC_SW]);
  flint_set_plan(NULL, 0);
}

// Each managed frame uses one CU with fixed input and output groups.
// Compatible producers have already populated a single device allocation.
void flint_join_i8(OMTensor *y, const OMTensor *a, const OMTensor *b, ...) {
  if (flint_frame_failed()) {
    memset(omTensorGetDataPtr(y), 0, omTensorGetNumElems(y));
    return;
  }
  if (flint_join_forwarding())
    return;
  const int64_t half = omTensorGetNumElems(a);
  if (half <= 0 || half != omTensorGetNumElems(b) || half != omTensorGetNumElems(y) - half) {
    fprintf(stderr, "Invalid FLINT channel join.\n");
    abort();
  }
  int8_t *dst = (int8_t *)omTensorGetDataPtr(y);
  memcpy(dst, omTensorGetDataPtr(a), half);
  memcpy(dst + half, omTensorGetDataPtr(b), half);
}
