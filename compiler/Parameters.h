#pragma once
#include "Compiler.h"
#include "llvm/ADT/MapVector.h"

namespace flint {
// Offsets initially follow logical graph order. Once tiling determines the
// read counts we can relocate whole records into the resident prefix.
struct Parameters {
  std::string data;
  llvm::DenseMap<mlir::Operation *, uint32_t> offsets;
  llvm::DenseMap<uint32_t, uint32_t> sizes;
  void append(mlir::Operation *op);
  uint32_t pin(llvm::MutableArrayRef<Command> commands, uint32_t budget);
};
void createInstruction(mlir::OpBuilder &b, const Command &cmd, llvm::StringRef origin);
} // namespace flint
