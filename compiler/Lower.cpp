// Select instructions directly from logical SSA values. All storage decisions
// are static. The resulting module contains only physical flint_isa ops.
#include "Parameters.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace flint {
namespace {
struct Allocation {
  unsigned start, stop, addr, size;
  Value value{};
};
struct Gap {
  unsigned base = 0, size = 0;
};

// Free ranges over the entire closed lifetime, in increasing address order.
SmallVector<Gap> gaps(ArrayRef<Allocation> placed, unsigned start, unsigned stop, unsigned limit) {
  SmallVector<std::pair<unsigned, unsigned>> occupied;
  for (auto a : placed)
    if (a.start <= stop && start <= a.stop)
      occupied.emplace_back(a.addr, a.addr + a.size);
  llvm::sort(occupied);
  SmallVector<Gap> free;
  unsigned cursor = 0;
  for (auto [addr, end] : occupied) {
    if (cursor < addr)
      free.push_back({cursor, addr - cursor});
    cursor = std::max(cursor, end);
  }
  if (cursor < limit)
    free.push_back({cursor, limit - cursor});
  return free;
}

Command transfer(Region src, uint32_t dst) {
  Command cmd{};
  cmd.op = !((src.address ^ dst) & Local) ? Copy : src.local() ? Store : Load;
  cmd.a = src.address;
  cmd.dst = dst;
  cmd.c = src.c;
  cmd.h = src.h;
  cmd.w = src.w;
  return cmd;
}

// Map output rows back through one kernel, clipping the halo at both edges.
std::pair<unsigned, unsigned> crop(Command &c, unsigned start, unsigned stop) {
  int raw = int(start * c.stride) - int(c.top);
  unsigned lo = std::max(0, raw);
  unsigned hi = std::min(c.h, (stop - 1) * c.stride + c.k - c.top);
  c.h = hi - lo;
  c.top = int(lo) - raw;
  c.oh = stop - start;
  return {lo, hi};
}

SmallVector<Command> tilePair(Command a, Command b, Gap gap, unsigned rows) {
  // Only the intermediate needs a local tile. Read and write the original CHW planes.
  for (rows = std::min(rows, b.oh); rows; --rows) {
    unsigned mid = std::min(b.h, (rows - 1) * b.stride + b.k);
    if (uint64_t(mid) * b.c * b.w <= gap.size)
      break;
  }
  SmallVector<Command> result;
  if (!rows)
    return result;
  uint32_t middle = Local + gap.base;
  for (unsigned start = 0; start < b.oh; start += rows) {
    unsigned stop = std::min(start + rows, b.oh);
    Command x = a, y = b;
    auto [lo, hi] = crop(y, start, stop);
    unsigned offset = crop(x, lo, hi).first;
    x.a += offset * a.w;
    x.pitch = a.h * a.w;
    y.dst += start * b.ow;
    y.b = b.oh * b.ow;
    x.dst = y.a = middle;
    result.push_back(x);
    result.push_back(y);
  }
  return result;
}

bool identityLookup(Operation *op) {
  if (!isa<MapOp, SiluOp>(op))
    return false;
  auto entries = op->getAttrOfType<DenseIntElementsAttr>("table").getValues<int8_t>();
  return llvm::all_of(llvm::seq(0, 256), [&](int i) { return entries[i] == i - 128; });
}

struct Planner {
  Options opts;
  unsigned capacity;
  Parameters params;
  SmallVector<Operation *> layers;
  SmallVector<Value> io, roots;
  llvm::DenseSet<Value> external, joined;
  llvm::DenseMap<Value, std::pair<Value, unsigned>> aliases;
  llvm::DenseMap<Value, Allocation> alloc;
  SmallVector<Allocation> local;
  llvm::DenseMap<unsigned, Gap> pairs;
  llvm::json::Object &report;
  uint64_t useful = 0;

  Planner(Options options, llvm::json::Object &report)
      : opts(options), capacity(opts.capacity - opts.pin), report(report) {}

  void order(ModuleOp module) {
    auto input = *module.getOps<InputOp>().begin();
    auto output = *module.getOps<OutputOp>().begin();
    io.push_back(input.getResult());
    llvm::append_range(io, output.getHeads());
    external.insert(io.begin(), io.end());
    SmallVector<Operation *> pending;
    for (Operation &op : module.getBody()->getOperations()) {
      if (isa<InputOp, OutputOp>(op))
        continue;
      if (!identityLookup(&op))
        params.append(&op);
      pending.push_back(&op);
      if (auto conv = dyn_cast<ConvOp>(op))
        useful += uint64_t(conv.getWeights().getNumElements()) * region(conv.getResult()).plane();
    }
    llvm::DenseSet<Value> ready{input.getResult()};
    auto available = [&](Operation *op) {
      return llvm::all_of(op->getOperands(), [&](Value x) { return ready.contains(x); });
    };
    while (!pending.empty()) {
      auto next = pending.begin();
      if (opts.chain && !layers.empty()) {
        Value prev = layers.back()->getResult(0);
        if (prev.hasOneUse()) {
          auto *user = *prev.getUsers().begin();
          if (!isa<OutputOp>(user) && available(user))
            next = llvm::find(pending, user);
        } else {
          // Materialize a fork's conversion now so the original can die
          // after its other consumer, before the branches join.
          auto map = llvm::find_if(pending, [&](Operation *op) {
            return isa<MapOp>(op) && op->getOperand(0) == prev;
          });
          if (map != pending.end())
            next = map;
        }
      }
      require(next != pending.end() && available(*next), "unscheduled operand");
      layers.push_back(*next);
      ready.insert((*next)->getResult(0));
      pending.erase(next);
    }
  }

  Value root(Value x) const {
    auto it = aliases.find(x);
    return it == aliases.end() ? x : it->second.first;
  }
  Region buffer(Value x) const {
    return region(x, alloc.lookup(root(x)).addr + aliases.lookup(x).second);
  }

  static unsigned inputPasses(const Command &c) {
    if (c.op != Conv)
      return 1;
    unsigned depth = c.c * c.k * c.k / 4;
    unsigned block = depth <= 128 ? 256 : depth <= 256 ? 128 : 64;
    return (c.m + block - 1) / block;
  }

  void placeSRAM() {
    // The activation port bursts up to 64 words. Spatial loaders stop
    // at row boundaries and the padded pool loop reads one word at a time.
    struct Traffic {
      uint64_t reads = 0, bytes = 0;
    };
    llvm::DenseMap<Value, Traffic> inputs;
    for (auto *op : layers) {
      if (joined.contains(op->getResult(0)))
        continue;
      unsigned span = 256, passes = 1;
      if (isa<ConvOp>(op)) {
        auto c = compute(op);
        passes = inputPasses(c);
        if (c.k > 1)
          span = std::min(span, c.w);
      } else if (isa<PoolOp>(op)) {
        span = 4;
      } else if (isa<ResizeOp>(op)) {
        span = std::min(span, region(op->getOperand(0)).w);
      }
      for (Value v : op->getOperands()) {
        auto &cost = inputs[root(v)];
        uint64_t size = region(v).size();
        cost.reads += passes * ((size + span - 1) / span);
        cost.bytes += passes * size;
      }
    }
    if (opts.reuse) {
      auto score = [&](Value x) {
        const auto &a = alloc[x];
        return double(inputs.lookup(x).reads) / a.size / (a.stop - a.start + 1);
      };
      llvm::stable_sort(roots, [&](Value x, Value y) { return score(x) > score(y); });
    }

    // A value that outlives its neighbors may split the space they free.
    // Try putting it against the upper edge and keep first fit on ties.
    Traffic best;
    for (bool useEdge : {false, true}) {
      SmallVector<Allocation> trial;
      unsigned last = 0;
      Traffic saved;
      for (Value x : roots) {
        const auto &a = alloc[x];
        if (external.contains(x) || a.size > capacity)
          continue;
        for (auto gap : gaps(trial, a.start, a.stop, capacity)) {
          if (gap.size < a.size)
            continue;
          if (useEdge && gap.base && gap.base + gap.size == capacity && a.stop > last)
            gap.base = capacity - a.size;
          trial.push_back({a.start, a.stop, gap.base, a.size, x});
          last = std::max(last, a.stop);
          auto cost = inputs.lookup(x);
          saved.reads += cost.reads;
          saved.bytes += a.size + cost.bytes;
          break;
        }
      }
      if (!useEdge || (saved.reads > best.reads && saved.bytes >= best.bytes)) {
        local = std::move(trial);
        best = saved;
      }
    }
    for (const auto &a : local)
      alloc[a.value].addr = Local | a.addr;
  }

  void place() {
    // A join owns all its slices for the union of their lifetimes. Leave
    // nested joins and repeated inputs as explicit copies.
    auto grouped = external;
    for (auto *op : layers) {
      auto concat = dyn_cast<ConcatOp>(op);
      if (!opts.alias || !concat || grouped.contains(concat.getResult()))
        continue;
      llvm::DenseSet<Value> seen;
      if (llvm::any_of(op->getOperands(), [&](Value x) {
            return grouped.contains(x) || !seen.insert(x).second;
          }))
        continue;
      unsigned offset = 0;
      Value y = concat.getResult();
      joined.insert(y);
      grouped.insert(y);
      for (Value x : op->getOperands()) {
        grouped.insert(x);
        aliases[x] = {y, offset};
        offset += region(x).size();
      }
    }
    for (unsigned i = 0; i < layers.size(); ++i) {
      auto touch = [&](Value v) {
        auto x = root(v);
        if (!alloc.count(x)) {
          roots.push_back(x);
          alloc[x] = {i, i, 0, region(x).size()};
        }
        alloc[x].stop = i;
      };
      touch(layers[i]->getResult(0));
      for (Value v : layers[i]->getOperands())
        touch(v);
    }
    placeSRAM();
    alloc[io.front()].start = 0;
    for (Value x : llvm::drop_begin(io))
      alloc[x].stop = layers.size();

    // Retain hot SRAM operands. Two DDR values connected by an identity
    // lookup can share one slice. Walk consumers first to flatten chains.
    if (!opts.alias)
      return;
    for (auto *op : llvm::reverse(layers)) {
      if (!identityLookup(op))
        continue;
      Value x = op->getOperand(0), y = op->getResult(0);
      if (grouped.contains(x) || external.contains(y) || buffer(x).local() || buffer(y).local())
        continue;
      auto &dst = alloc[root(y)];
      dst.start = std::min(dst.start, alloc[x].start);
      dst.stop = std::max(dst.stop, alloc[x].stop);
      aliases[x] = {root(y), aliases.lookup(y).second};
      grouped.insert(x);
      alloc.erase(x);
    }
  }

  Command compute(Operation *op) const {
    auto x = buffer(op->getOperand(0)), y = buffer(op->getResult(0));
    Command c{};
    c.a = x.address;
    c.dst = y.address;
    c.c = x.c;
    c.h = x.h;
    c.w = x.w;
    c.params = params.offsets.lookup(op);
    if (auto conv = dyn_cast<ConvOp>(op)) {
      c.op = Conv;
      c.m = y.c;
      c.oh = y.h;
      c.ow = y.w;
      c.k = conv.getWeights().getType().getShape()[2];
      c.stride = conv.getStride();
      c.left = conv.getPads()[1];
      c.top = conv.getPads()[0];
    } else if (isa<AddOp>(op)) {
      c.op = Add;
      c.b = buffer(op->getOperand(1)).address;
    } else if (isa<MapOp, SiluOp>(op)) {
      c.op = Map;
    } else if (isa<PoolOp>(op)) {
      c.op = MaxPool;
    } else if (isa<ResizeOp>(op)) {
      c.op = Resize;
    } else {
      throw std::runtime_error("unsupported logical operation");
    }
    return c;
  }

  // Splitting small pointwise planes can cost more input runs than the
  // intermediate saves. Count each channel independently before page splits.
  struct Cost { uint64_t bytes, reads; };
  Cost cost(ArrayRef<Command> steps) const {
    Cost total{64 * steps.size(), 0};
    for (auto &c : steps) {
      total.bytes += params.sizes.lookup(c.params);
      if (!c.input().local()) {
        total.bytes += uint64_t(c.input().size()) * inputPasses(c);
        if (c.k == 1) {
          for (unsigned m = 0; m < c.m; m += 256) {
            unsigned active = std::min(256u, c.m - m);
            unsigned span = c.c > 256 || active > 128 ? 64 :
                            c.c > 128 || active > 64 ? 128 : 256;
            total.reads += uint64_t(c.c) * llvm::divideCeil(c.input().plane(), span);
          }
        } else {
          total.reads += uint64_t(c.c) * c.h * inputPasses(c) * llvm::divideCeil(c.w, 256);
        }
      }
      if (!c.output().local())
        total.bytes += c.output().size();
    }
    return total;
  }

  void chooseTiles() {
    uint64_t mask = opts.tileMask.value_or(0);
    for (unsigned i = 0; opts.rows && i + 1 < layers.size(); ++i) {
      auto *producer = layers[i], *consumer = layers[i + 1];
      auto x = producer->getResult(0);
      if (!isa<ConvOp>(producer) || !isa<ConvOp>(consumer) || !x.hasOneUse() ||
          consumer->getOperand(0) != x || aliases.count(x) || buffer(x).local())
        continue;
      Command a = compute(producer), b = compute(consumer);
      if (a.w % 4 || b.ow % 4 || (a.input().local() && a.input().overlaps(b.output())))
        continue;
      Gap best;
      for (auto gap : gaps(local, i, i + 1, capacity))
        if (gap.size > best.size)
          best = gap;
      auto trial = tilePair(a, b, best, opts.rows);
      auto tiled = cost(trial), whole = cost({a, b});
      if (!trial.empty() && tiled.bytes < whole.bytes && tiled.reads <= whole.reads) {
        // Consume both layers even if this pair is disabled. Otherwise
        // the consumer could become a substitute producer in the next pair.
        if (!opts.tileMask || (mask & 1))
          pairs[i] = best;
        mask >>= 1;
        ++i;
      }
    }
    require(!mask, "tile mask selects an unavailable pair");
  }

  unsigned bindDDR() {
    // Assign disjoint I/O first. Temporaries can reuse the image after its
    // final read and the heads before their first writes.
    auto order = io;
    for (Value x : roots)
      if (!external.contains(x) && !aliases.count(x))
        order.push_back(x);
    llvm::stable_sort(llvm::drop_begin(order, io.size()),
                      [&](Value a, Value b) { return alloc[a].start < alloc[b].start; });
    SmallVector<Allocation> arena;
    unsigned peak = 0;
    for (Value x : order) {
      auto &a = alloc[x];
      if ((a.addr & Local) || (pairs.count(a.start) && layers[a.start]->getResult(0) == x))
        continue;
      // The final tile still reads the first input while the second
      // convolution writes output. Protect the source through both calls.
      if (pairs.count(a.stop))
        ++a.stop;
      auto free = external.contains(x) ? gaps(arena, 0, layers.size(), Local - 1)
                                       : gaps(arena, a.start, a.stop, Local - 1);
      auto it = llvm::find_if(free, [&](Gap gap) { return gap.size >= a.size; });
      require(it != free.end(), "device memory exhausted");
      a.addr = it->base;
      arena.push_back(a);
      peak = std::max(peak, a.addr + a.size);
    }
    return peak;
  }

  void run(ModuleOp module) {
    order(module);
    place();
    chooseTiles();
    unsigned ddr = bindDDR();
    SmallVector<Command> commands;
    SmallVector<StringRef> origins;
    llvm::json::Array tiled, names;
    auto add = [&](Command cmd, Value origin) {
      commands.push_back(cmd);
      origins.push_back(tensor(origin));
      names.push_back(tensor(origin).str());
    };
    for (unsigned i = 0; i < layers.size(); ++i) {
      Operation *op = layers[i];
      Value y = op->getResult(0);
      if (pairs.count(i)) {
        auto *next = layers[i + 1];
        auto steps = tilePair(compute(op), compute(next), pairs[i], opts.rows);
        for (unsigned j = 0; j < steps.size(); ++j)
          add(steps[j], j % 2 ? next->getResult(0) : y);
        tiled.push_back(llvm::json::Array{tensor(y).str(), steps.size() / 2});
        alloc.erase(y);
        ++i;
      } else if (isa<ConcatOp>(op)) {
        if (!joined.contains(y)) {
          auto dst = buffer(y).address;
          for (Value v : op->getOperands()) {
            add(transfer(buffer(v), dst), y);
            dst += region(v).size();
          }
        }
      } else if (identityLookup(op)) {
        auto src = buffer(op->getOperand(0)), dst = buffer(y);
        if (src.address != dst.address)
          add(transfer(src, dst.address), y);
      } else {
        add(compute(op), y);
      }
    }

    llvm::json::Object storage, slices;
    for (auto [x, a] : alloc)
      storage[tensor(x)] = llvm::json::Object{{"start", a.start}, {"stop", a.stop},
                                             {"addr", a.addr}, {"size", a.size}};
    for (auto [x, slice] : aliases)
      slices[tensor(x)] = llvm::json::Array{tensor(slice.first).str(), slice.second};
    report["allocations"] = std::move(storage);
    report["aliases"] = std::move(slices);
    report["tiled"] = std::move(tiled);
    report["origins"] = std::move(names);
    report["useful_macs"] = useful;

    SmallVector<int64_t> descriptors;
    for (Value v : io) {
      Region r = buffer(v);
      descriptors.append({r.address, r.c, r.h, r.w});
    }
    uint32_t resident = params.pin(commands, opts.pin);
    OpBuilder builder(module.getContext());
    auto bytes = DenseIntElementsAttr::get(
        RankedTensorType::get({int64_t(params.data.size())}, builder.getI8Type()),
        ArrayRef<int8_t>(reinterpret_cast<const int8_t *>(params.data.data()), params.data.size()));
    auto *block = module.getBody();
    block->clear();
    builder.setInsertionPointToEnd(block);
    builder.create<device::ProgramOp>(builder.getUnknownLoc(), opts.capacity, ddr, resident,
                                      descriptors, bytes);
    for (unsigned i = 0; i < commands.size(); ++i)
      createInstruction(builder, commands[i], origins[i]);
  }
};

struct LowerPass : PassWrapper<LowerPass, OperationPass<ModuleOp>> {
  Options opts;
  llvm::json::Object &report;
  LowerPass(Options opts, llvm::json::Object &report) : opts(opts), report(report) {}
  StringRef getArgument() const override { return "flint-lower-to-isa"; }
  void runOnOperation() override {
    try {
      Planner(opts, report).run(getOperation());
    } catch (const std::exception &error) {
      emitError(getOperation().getLoc(), error.what());
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<Pass> lowerToISA(Options opts, llvm::json::Object &report) {
  return std::make_unique<LowerPass>(opts, report);
}
} // namespace flint
