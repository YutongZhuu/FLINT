#include "Compiler.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <cmath>

#define GET_OP_CLASSES
#include "Ops.cpp.inc"

using namespace mlir;

namespace flint {
namespace {
struct FlintDialect final : Dialect {
  static StringRef getDialectNamespace() { return "flint"; }
  explicit FlintDialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<FlintDialect>()) {
    addOperations<InputOp, ConvOp, SiluOp, MapOp, AddOp, PoolOp, ResizeOp, ConcatOp, OutputOp>();
  }
};

struct ISADialect final : Dialect {
  static StringRef getDialectNamespace() { return "flint_isa"; }
  explicit ISADialect(MLIRContext *ctx)
      : Dialect(getDialectNamespace(), ctx, TypeID::get<ISADialect>()) {
    using namespace device;
    addOperations<ProgramOp, LoadOp, StoreOp, CopyOp, ConvolveOp, LookupOp,
                  ResidualOp, MaxPoolOp, UpsampleOp>();
  }
};
} // namespace

void registerDialects(MLIRContext &ctx) {
  ctx.getOrLoadDialect<FlintDialect>();
  ctx.getOrLoadDialect<ISADialect>();
}

static LogicalResult checkActivation(Operation *op) {
  auto s = cast<RankedTensorType>(op->getResult(0).getType()).getShape();
  if (llvm::any_of(s, [](int64_t d) { return d <= 0 || d > 65535; }) ||
      s[0] * s[1] * s[2] >= Local || (s[1] * s[2]) % 4)
    return op->emitOpError("requires a word-aligned, addressable CHW tensor");
  return success();
}

LogicalResult InputOp::verify() { return checkActivation(*this); }

LogicalResult ConvOp::verify() {
  if (failed(checkActivation(*this)))
    return failure();
  auto w = getWeights().getType().getShape();
  auto pads = getPads();
  auto stride = getStride();
  Region x = region(getInput()), y = region(getResult());
  auto fits = [&](int64_t padded, int64_t kernel, int64_t output) {
    return padded >= kernel && (padded - kernel) / int64_t(stride) + 1 == output;
  };
  if (w.size() != 4 || w[0] != y.c || w[1] != x.c || w[2] != w[3] ||
      (w[2] != 1 && w[2] != 3 && w[2] != 6) || getBias().getNumElements() != y.c ||
      (stride != 1 && stride != 2) || pads.size() != 4 ||
      llvm::any_of(pads, [&](int64_t p) { return p < 0 || p >= w[2]; }) ||
      !fits(x.h + pads[0] + pads[2], w[2], y.h) ||
      !fits(x.w + pads[1] + pads[3], w[3], y.w))
    return emitOpError("invalid convolution geometry");
  Command cmd{Conv, 0, 0, x.c, x.h, x.w, 0, y.c, y.h, y.w, uint32_t(w[2]),
              uint32_t(stride), uint32_t(pads[1]), uint32_t(pads[0]), 0, 0};
  if (!cmd.macShape())
    return emitOpError("unsupported MAC shape");
  for (auto zero : {getXZeroAttr(), getWZeroAttr(), getYZeroAttr()})
    if (zero.getInt() < -128 || zero.getInt() > 127)
      return emitOpError("zero point outside INT8");
  float scale = getScale().convertToFloat();
  if (!std::isnormal(scale) || scale < 0 || (getSilu() && getSilu()->getNumElements() != 256))
    return emitOpError("invalid requantization scale or SiLU table");
  return success();
}

static LogicalResult checkLookup(Operation *op, unsigned size) {
  if (op->getAttrOfType<DenseIntElementsAttr>("table").getNumElements() != size ||
      llvm::any_of(op->getOperandTypes(), [&](Type t) { return t != op->getResult(0).getType(); }))
    return op->emitOpError("invalid table size or broadcast");
  return checkActivation(op);
}

LogicalResult MapOp::verify() { return checkLookup(*this, 256); }
LogicalResult SiluOp::verify() { return checkLookup(*this, 256); }
LogicalResult AddOp::verify() {
  if (!getRatio().isFinite() || getRatio().convertToDouble() <= 0)
    return emitOpError("expected a positive, finite residual scale ratio");
  return checkLookup(*this, 65536);
}
LogicalResult PoolOp::verify() {
  if (getInput().getType() != getResult().getType())
    return emitOpError("5x5 pool with two pixels of padding must preserve shape");
  return checkActivation(*this);
}
LogicalResult ResizeOp::verify() {
  auto x = region(getInput()), y = region(getResult());
  if (x.c != y.c || 2 * x.h != y.h || 2 * x.w != y.w)
    return emitOpError("expected nearest 2x upsampling");
  return checkActivation(*this);
}
LogicalResult ConcatOp::verify() {
  auto y = region(getResult());
  uint64_t channels = 0;
  for (Value v : getInputs()) {
    auto x = region(v);
    if (x.h != y.h || x.w != y.w)
      return emitOpError("incompatible channel slices");
    channels += x.c;
  }
  if (channels != y.c)
    return emitOpError("wrong channel count");
  return checkActivation(*this);
}

namespace {
// A shared convolution must retain the original rounded codes for its other
// consumers. Its SiLU users lower to independent MAPs in that case.
struct FoldSilu : OpRewritePattern<SiluOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(SiluOp op, PatternRewriter &rewriter) const override {
    auto conv = op.getInput().getDefiningOp<ConvOp>();
    if (!conv || !conv->hasOneUse() || conv.getSilu())
      return failure();
    rewriter.modifyOpInPlace(conv, [&] {
      conv.setSiluAttr(op.getTable());
      conv.setTensorAttr(op.getTensorAttr());
    });
    rewriter.replaceOp(op, conv.getResult());
    return success();
  }
};

struct FusePass : PassWrapper<FusePass, OperationPass<ModuleOp>> {
  StringRef getArgument() const override { return "flint-fuse-silu"; }
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSilu>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
std::unique_ptr<Pass> fuseSilu() { return std::make_unique<FusePass>(); }
} // namespace flint
