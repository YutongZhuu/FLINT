#include "Compiler.h"
#include "Parameters.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
using namespace flint;
namespace cl = llvm::cl;
namespace {
cl::opt<std::string> input(cl::Positional, cl::Required, cl::desc("model.onnx | graph.mlir[bc]"));
cl::opt<std::string> out("out", cl::init("build/npu"), cl::desc("Output directory"));
cl::opt<unsigned> kib("kib", cl::init(256), cl::desc("Total SRAM in KiB"));
cl::opt<unsigned> pin("pin", cl::init(0), cl::desc("Weight reservation in KiB"));
cl::opt<unsigned> rows("rows", cl::init(0), cl::desc("Tile height limit, default untiled"));
cl::opt<uint64_t> tileMask("tile-mask", cl::desc("Select baseline tile pairs, low bit first"));
cl::opt<std::string> order("order", cl::init("graph"), cl::desc("graph or chain"));
cl::opt<std::string> policy("policy", cl::init("first"), cl::desc("first or reuse"));
cl::opt<bool> copyJoins("copy", cl::desc("Copy channel joins"));
cl::opt<bool> armHeads("arm-heads", cl::desc("Emit the final YOLO projections for the Arm CPU"));
cl::opt<bool> dumpIR("emit-mlir", cl::desc("Write both MLIR stages"));
cl::opt<bool> importOnly("import-only", cl::desc("Save reusable logical MLIR bytecode"));

void writeFile(StringRef file, llvm::function_ref<void(llvm::raw_ostream &)> write) {
  std::string path = out.getValue() + "/" + file.str();
  std::error_code ec;
  llvm::raw_fd_ostream stream(path, ec);
  require(!ec, path + ": " + ec.message());
  write(stream);
  stream.close();
  if (stream.has_error()) {
    stream.clear_error();
    throw std::runtime_error("failed to write " + path);
  }
}

void prepareEndpoints(ModuleOp module, llvm::json::Object &report) {
  auto &ops = module.getBody()->getOperations();
  require(!ops.empty() && isa<InputOp>(ops.front()) && isa<OutputOp>(ops.back()),
          "expected flint.input and flint.output");
  auto image = cast<InputOp>(ops.front());
  auto heads = cast<OutputOp>(ops.back());
  auto shape = region(image.getResult());
  report["image"] = image.getTensor().str();
  report["shape"] = llvm::json::Array{shape.c, shape.h, shape.w};
  llvm::json::Array outputs;
  llvm::StringSet<> names;
  for (Operation &op : ops) {
    require(op.getName().getDialectNamespace() == "flint" &&
                (!isa<InputOp>(op) || &op == &ops.front()) &&
                (!isa<OutputOp>(op) || &op == &ops.back()),
            "expected a single logical FLINT graph");
    if (isa<OutputOp>(op))
      continue;
    auto name = tensor(op.getResult(0));
    require(!name.empty() && names.insert(name).second && !op.use_empty(),
            "duplicate, empty or unused activation " + name);
  }
  for (Value v : heads.getHeads())
    outputs.push_back(tensor(v).str());
  require(!outputs.empty() && outputs.size() <= MaxOutputs, "invalid output count");
  if (armHeads) {
    // Cut before placement so the feature maps stay live in DDR without
    // copying them. Reuse the exact parameter encoding of the dense kernel.
    require(outputs.size() == 3, "expected three YOLO projections");
    report["dense_outputs"] = std::move(outputs);
    outputs = llvm::json::Array{};
    Parameters params;
    for (unsigned i = 0; i < 3; ++i) {
      Value y = heads->getOperand(i);
      auto conv = y.getDefiningOp<ConvOp>();
      require(conv && y.hasOneUse() && !conv.getSilu() && conv.getStride() == 1 &&
                  conv.getWeights().getType().getShape()[2] == 1 &&
                  region(conv.getInput()).c == (64U << i) && region(y).c == 255 &&
                  region(y).h * (8U << i) == shape.h && region(y).w * (8U << i) == shape.w,
              "expected terminal 1x1 YOLO projection");
      params.append(conv);
      outputs.push_back(tensor(conv.getInput()).str());
      heads->setOperand(i, conv.getInput());
      conv.erase();
    }
    writeFile("projections.bin", [&](auto &os) { os << params.data; });
  }
  report["outputs"] = std::move(outputs);
}
} // namespace

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv, "FLINT accelerator compiler\n");
  try {
    require(kib < Local / 1024 && pin <= kib, "invalid SRAM reservation");
    require(order == "graph" || order == "chain", "invalid order");
    require(policy == "first" || policy == "reuse", "invalid policy");
    Options opts{kib * 1024, pin * 1024, rows, order == "chain", !copyJoins, policy == "reuse"};
    if (tileMask.getNumOccurrences())
      opts.tileMask = tileMask.getValue();
    MLIRContext ctx(MLIRContext::Threading::DISABLED);
    ctx.printOpOnDiagnostic(false);
    registerDialects(ctx);
    auto data = llvm::MemoryBuffer::getFileOrSTDIN(input);
    require(bool(data), "could not open " + input.getValue());
    StringRef buffer = (*data)->getBuffer();
    auto module = StringRef(input).ends_with(".onnx") || input == "-"
                      ? importModel(ctx, buffer) : parseSourceString<ModuleOp>(buffer, &ctx);
    require(module && succeeded(verify(*module)), "invalid input module");
    if (auto ec = llvm::sys::fs::create_directories(out))
      throw std::runtime_error(ec.message());
    llvm::json::Object report;
    if (module->getOps<device::ProgramOp>().empty()) {
      PassManager fusion(&ctx);
      fusion.addPass(fuseSilu());
      require(succeeded(fusion.run(*module)), "fusion failed");
      prepareEndpoints(*module, report);
      if (dumpIR)
        writeFile("flint.mlir", [&](auto &os) { module->print(os); });
      if (importOnly) {
        writeFile("graph.mlirbc", [&](auto &os) {
          require(succeeded(writeBytecodeToFile(*module, os)), "cannot serialize graph");
        });
      } else {
        PassManager backend(&ctx);
        backend.addPass(lowerToISA(opts, report));
        require(succeeded(backend.run(*module)), "ISA lowering failed");
      }
    } else {
      require(!importOnly && !armHeads, "expected logical graph for import or Arm heads");
    }
    if (!importOnly) {
      if (dumpIR)
        writeFile("flint_isa.mlir", [&](auto &os) { module->print(os); });
      std::string binary;
      llvm::raw_string_ostream stream(binary);
      emitBinary(*module, stream);
      writeFile("program.flint", [&](auto &os) { os << binary; });
    }
    llvm::outs() << llvm::json::Value(std::move(report)) << "\n";
    return 0;
  } catch (const std::exception &e) {
    llvm::errs() << "flint-compile: " << e.what() << "\n";
    return 1;
  }
}
