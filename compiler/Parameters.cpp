#include "Parameters.h"
#include "llvm/Support/EndianStream.h"
#include <cmath>

using namespace mlir;
using llvm::support::endian::Writer;
namespace flint {
namespace {
void writeBytes(Writer &out, DenseIntElementsAttr attr) {
  if (attr.isSplat())
    out.OS << std::string(attr.getNumElements(), attr.getSplatValue<int8_t>());
  else
    out.OS.write(attr.getRawData().data(), attr.getRawData().size());
}

// For each shift, intersect the allowed bias intervals for all 256 skip
// codes x in each column y. At saturation only one side is constrained.
// Requiring INT32 headroom also covers x = -128 and both signs of bias.
void encodeAdd(Writer &out, AddOp op) {
  auto values = op.getTable().getValues<int8_t>();
  double ratio = op.getRatio().convertToDouble();
  for (unsigned shift = 0; shift < 24; ++shift) {
    int64_t unit = 1LL << shift;
    double scaled = std::nearbyint(ratio * unit);
    if (scaled * 128 > INT32_MAX)
      break;
    int32_t mul = scaled;
    int64_t bound = INT32_MAX - int64_t(mul) * 128;
    int32_t bias[256];
    bool exact = true;
    for (int y = 0; y < 256 && exact; ++y) {
      int64_t lo = -bound, hi = bound;
      for (int x = -128; x < 128; ++x) {
        int64_t t = values[(x + 128) * 256 + y];
        if (t != -128)
          lo = std::max(lo, t * unit - x * mul);
        if (t != 127)
          hi = std::min(hi, (t + 1) * unit - 1 - x * mul);
      }
      exact = lo <= hi;
      if (exact)
        bias[y] = std::clamp<int64_t>(0, lo, hi);
    }
    if (exact) {
      out.write(mul);
      out.write(shift);
      out.write(ArrayRef<int32_t>(bias));
      return;
    }
  }
  throw std::runtime_error("no exact INT32 ADD encoding for " + op.getTensor().str());
}
} // namespace

void Parameters::append(Operation *op) {
  uint32_t pos = data.size();
  llvm::raw_string_ostream stream(data);
  Writer out(stream, llvm::endianness::little);
  if (auto conv = dyn_cast<ConvOp>(op)) {
    out.write(int32_t(conv.getXZeroAttr().getInt()));
    out.write(int32_t(conv.getWZeroAttr().getInt()));
    out.write(int32_t(conv.getYZeroAttr().getInt()));
    out.write(uint32_t(conv.getSilu().has_value()));
    out.write(conv.getScale().convertToFloat());
    writeBytes(out, conv.getWeights());
    for (int32_t bias : conv.getBias().getValues<int32_t>())
      out.write(bias);
    if (auto table = conv.getSilu())
      writeBytes(out, *table);
  } else if (auto add = dyn_cast<AddOp>(op)) {
    encodeAdd(out, add);
  } else if (isa<MapOp, SiluOp>(op)) {
    writeBytes(out, op->getAttrOfType<DenseIntElementsAttr>("table"));
  } else {
    return;
  }
  require(data.size() < Local && data.size() % 4 == 0, "invalid constant size");
  offsets[op] = pos;
  sizes[pos] = data.size() - pos;
}

uint32_t Parameters::pin(MutableArrayRef<Command> commands, uint32_t budget) {
  if (!budget)
    return 0;
  auto hasParams = [](const Command &c) { return c.op == Conv || c.op == Map || c.op == Add; };
  llvm::MapVector<uint32_t, unsigned> reads;
  for (auto &c : commands)
    if (hasParams(c))
      reads[c.params] += c.op == Conv;
  SmallVector<uint32_t> convs;
  for (auto [pos, count] : reads)
    if (count)
      convs.push_back(pos);
  llvm::stable_sort(convs, [&](uint32_t a, uint32_t b) {
    return std::tie(reads[a], sizes[a]) > std::tie(reads[b], sizes[b]);
  });
  std::string reordered;
  llvm::DenseMap<uint32_t, uint32_t> relocated;
  auto append = [&](uint32_t pos) {
    relocated[pos] = reordered.size();
    reordered.append(data, pos, sizes[pos]);
  };
  for (uint32_t pos : convs)
    if (reordered.size() + sizes[pos] <= budget)
      append(pos);
  uint32_t resident = reordered.size();
  for (auto &entry : reads)
    if (!relocated.count(entry.first))
      append(entry.first);
  for (auto &c : commands)
    if (hasParams(c))
      c.params = relocated.lookup(c.params);
  data.swap(reordered);
  return resident;
}
} // namespace flint
