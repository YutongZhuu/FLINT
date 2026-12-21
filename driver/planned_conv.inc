// Included in the staged MyConv.c after my_conv_qdq_i8. ONNX-MLIR custom
// calls put the destination first and may append node/domain attributes.
void flint_conv_i8(OMTensor *y, const OMTensor *x, const OMTensor *xs,
    const OMTensor *xz, const OMTensor *w, const OMTensor *ws,
    const OMTensor *wz, const OMTensor *b, const OMTensor *bs,
    const OMTensor *bz, const OMTensor *ys, const OMTensor *yz,
    const OMTensor *metadata, ...) {
  const int32_t *p = (const int32_t *)omTensorGetDataPtr(metadata);
  if (!p || omTensorGetDataType(metadata) != ONNX_TYPE_INT32 ||
      omTensorGetNumElems(metadata) != MAC_FIELDS || p[MAC_VERSION] != FLINT_PLAN_VERSION) {
    fprintf(stderr, "Invalid FLINT memory plan. Recompile the model and runtime together.\n");
    abort();
  }
  if (flint_frame_failed()) {
    memset(omTensorGetDataPtr(y), 0, omTensorGetNumElems(y));
    return;
  }
  // Unmanaged callers and diagnostic runs always materialize host tensors.
  if (flint_frame_id() && !force_cpu_requested() &&
      !env_flag_enabled("MYACCEL_DISABLE_BO_POOL") &&
      !env_flag_enabled("FLINT_DISABLE_RESIDENCY"))
    flint_set_plan(p);
  my_conv_qdq_i8(y, x, xs, xz, w, ws, wz, b, bs, bz, ys, yz, 1, 1, 1,
      p[MAC_LEFT], p[MAC_TOP], p[MAC_SH], p[MAC_SW]);
  flint_set_plan(NULL);
}
