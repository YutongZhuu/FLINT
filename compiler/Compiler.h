#pragma once

#include "Npu.h"
#include "llvm/Support/JSON.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include <optional>

#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace flint {
struct Options {
  unsigned capacity = 256 * 1024, pin = 0, rows = 64;
  bool chain = false, alias = true, reuse = false;
  std::optional<uint64_t> tileMask = std::nullopt;
};

void registerDialects(mlir::MLIRContext &context);
mlir::OwningOpRef<mlir::ModuleOp> importModel(mlir::MLIRContext &context, llvm::StringRef data);
std::unique_ptr<mlir::Pass> fuseSilu();
std::unique_ptr<mlir::Pass> lowerToISA(Options options, llvm::json::Object &report);
void emitBinary(mlir::ModuleOp module, llvm::raw_ostream &out);

inline llvm::StringRef tensor(mlir::Value v) {
  return v.getDefiningOp()->getAttrOfType<mlir::StringAttr>("tensor").getValue();
}
inline Region region(mlir::Value v, uint32_t addr = 0) {
  auto s = mlir::cast<mlir::RankedTensorType>(v.getType()).getShape();
  return {addr, uint32_t(s[0]), uint32_t(s[1]), uint32_t(s[2])};
}
inline void require(bool valid, const llvm::Twine &message) {
  if (!valid)
    throw std::runtime_error(message.str());
}
} // namespace flint
