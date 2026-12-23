// The assembler consumes only verified flint_isa operations. It shares the
// FLNT v1 geometry and address guards with the HLS engine and the XRT runner.
#include "Parameters.h"
#include "llvm/Support/EndianStream.h"
#include <cmath>

using namespace mlir;
namespace flint {
using namespace device;

void createInstruction(OpBuilder &b, const Command &c, StringRef origin) {
  int64_t shape[] = {c.c, c.h, c.w};
  int64_t output[] = {c.m, c.oh, c.ow};
  auto loc = b.getUnknownLoc();
  switch (c.op) {
  case Load:
    b.create<LoadOp>(loc, c.a, c.dst, shape, origin, c.pitch);
    break;
  case Store:
    b.create<StoreOp>(loc, c.a, c.dst, shape, origin, c.b);
    break;
  case Copy:
    b.create<CopyOp>(loc, c.a, c.dst, shape, origin, c.pitch, c.b);
    break;
  case Conv:
    b.create<ConvolveOp>(loc, c.a, c.dst, shape, origin, output, c.k, c.stride, c.left, c.top,
                         c.params, c.pitch, c.b);
    break;
  case Map:
    b.create<LookupOp>(loc, c.a, c.dst, shape, origin, c.params);
    break;
  case Add:
    b.create<ResidualOp>(loc, c.a, c.dst, shape, origin, c.b, c.params);
    break;
  case MaxPool:
    b.create<MaxPoolOp>(loc, c.a, c.dst, shape, origin);
    break;
  case Resize:
    b.create<UpsampleOp>(loc, c.a, c.dst, shape, origin);
    break;
  default:
    throw std::runtime_error("unknown instruction");
  }
}

namespace {
uint32_t word(uint64_t v) {
  require(v <= UINT32_MAX, "operand does not fit a FLNT word");
  return v;
}

Command decode(Operation &op) {
  auto get = [&](StringRef key) {
    return word(op.getAttrOfType<IntegerAttr>(key).getInt());
  };
  require(op.getName().getDialectNamespace() == "flint_isa" && !isa<ProgramOp>(op),
          "expected an ISA instruction");
  auto shape = op.getAttrOfType<DenseI64ArrayAttr>("shape").asArrayRef();
  require(shape.size() == 3, "expected a CHW instruction shape");
  Command c{};
  c.a = get("src");
  c.dst = get("dst");
  c.c = word(shape[0]);
  c.h = word(shape[1]);
  c.w = word(shape[2]);
  if (isa<LoadOp, StoreOp, CopyOp>(op)) {
    c.op = isa<LoadOp>(op) ? Load : isa<StoreOp>(op) ? Store : Copy;
    if (c.op != Store)
      c.pitch = get("srcPitch");
    if (c.op != Load)
      c.b = get("dstPitch");
  } else if (auto conv = dyn_cast<ConvolveOp>(op)) {
    c.op = Conv;
    auto y = conv.getOutputShape();
    require(y.size() == 3, "expected a CHW convolution result");
    c.m = word(y[0]);
    c.oh = word(y[1]);
    c.ow = word(y[2]);
    c.k = get("kernel");
    c.stride = get("stride");
    c.left = get("left");
    c.top = get("top");
    c.pitch = get("srcPitch");
    c.b = get("dstPitch");
    c.params = get("params");
  } else if (isa<LookupOp, ResidualOp>(op)) {
    c.op = isa<LookupOp>(op) ? Map : Add;
    c.params = get("params");
    if (c.op == Add)
      c.b = get("rhs");
  } else if (isa<MaxPoolOp, UpsampleOp>(op)) {
    c.op = isa<MaxPoolOp>(op) ? MaxPool : Resize;
  } else {
    throw std::runtime_error("unsupported instruction");
  }
  return c;
}

void checkRecord(const Command &c, const Header &header, const char *data) {
  if (c.op != Conv && c.op != Add)
    return;
  auto read = [&](int i) {
    return llvm::support::endian::read32le(data + c.params + i * 4);
  };
  if (c.op == Conv) {
    for (int i = 0; i < 3; ++i)
      require(int32_t(read(i)) >= -128 && int32_t(read(i)) <= 127, "invalid convolution zero point");
    auto scale = llvm::bit_cast<float>(read(4));
    auto size = 20ULL + uint64_t(c.c) * c.m * c.k * c.k + c.m * 4 + 256ULL * read(3);
    require(read(3) <= 1 && std::isnormal(scale) && scale > 0 && size <= UINT32_MAX &&
                c.parametersFit(header, size), "invalid convolution record");
  } else {
    require(read(1) <= 23, "invalid residual shift");
    int64_t range = std::abs(int64_t(int32_t(read(0)))) * 128;
    for (int i = 2; i < 258; ++i)
      require(range + std::abs(int64_t(int32_t(read(i)))) <= INT32_MAX, "invalid residual bias");
  }
}
} // namespace

void emitBinary(ModuleOp module, llvm::raw_ostream &out) {
  auto &ops = module.getBody()->getOperations();
  require(!ops.empty() && isa<ProgramOp>(ops.front()), "expected flint_isa.program");
  auto program = cast<ProgramOp>(ops.front());
  auto io = program.getIo();
  require(io.size() >= 8 && io.size() % 4 == 0, "invalid I/O descriptors");
  auto constants = program.getConstants();
  uint32_t length = word(constants.getNumElements());
  Header h{Magic, 1, word(program.getSram()), word(program.getDdr()), word(io.size() / 4 - 1),
           word(ops.size() - 1), length, word(program.getResident())};
  auto size = word(32ULL + io.size() * 4 + 64ULL * h.commands + h.constants);
  require(h.valid(size, h.ddr, Local - 1), "invalid FLNT header");
  std::string splat;
  const char *data = constants.getRawData().data();
  if (constants.isSplat()) {
    splat.assign(length, constants.getSplatValue<int8_t>());
    data = splat.data();
  }
  llvm::support::endian::Writer writer(out, llvm::endianness::little);
  writer.write(ArrayRef<uint32_t>{h.magic, h.version, h.sram, h.ddr, h.outputs, h.commands,
                                  h.constants, h.pinned});
  SmallVector<Region> seen;
  for (unsigned i = 0; i < io.size(); i += 4) {
    Region r{word(io[i]), word(io[i + 1]), word(io[i + 2]), word(io[i + 3])};
    require(!r.local() && r.fits(h) &&
                llvm::none_of(seen, [&](auto &other) { return r.overlaps(other); }),
            "invalid I/O buffer");
    seen.push_back(r);
    writer.write(ArrayRef<uint32_t>{r.address, r.c, r.h, r.w});
  }
  unsigned pc = 0;
  for (Operation &op : llvm::drop_begin(ops)) {
    Command c = decode(op);
    auto status = c.validate(h);
    require(status == Success, "invalid instruction " + Twine(pc) + " (status " + Twine(status) + ")");
    checkRecord(c, h, data);
    writer.write(ArrayRef<uint32_t>{c.op, c.a, c.dst, c.c, c.h, c.w, c.b, c.m, c.oh, c.ow,
                                    c.k, c.stride, c.left, c.top, c.params, c.pitch});
    ++pc;
  }
  if (length)
    out.write(data, length);
}
} // namespace flint
