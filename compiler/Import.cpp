// Import the static INT8 region. The input quantizer and detection decoder
// stay in the original ONNX model and are identified by their tensor names.
#include "Compiler.h"
#include "onnx/checker.h"
#include "onnx/defs/tensor_proto_util.h"
#include "onnx/shape_inference/implementation.h"
#include "onnxruntime_cxx_api.h"
#include <cmath>
#include <map>
#include <set>

using namespace mlir;
namespace flint {
namespace {
using Node = onnx::NodeProto;
using Tensor = onnx::TensorProto;
using std::string;
using std::vector;

bool is(const Node &n, StringRef op) {
  return n.domain().empty() && n.op_type() == op;
}

const onnx::AttributeProto &attr(const Node &n, StringRef key) {
  for (auto &a : n.attribute())
    if (a.name() == key)
      return a;
  return onnx::AttributeProto::default_instance();
}

vector<int64_t> ints(const Node &n, StringRef key, vector<int64_t> fallback = {}) {
  const auto &a = attr(n, key);
  return a.name().empty() ? fallback : vector<int64_t>(a.ints().begin(), a.ints().end());
}

vector<int8_t> bytes(const Tensor &t) {
  require(t.data_type() == Tensor::INT8, "expected INT8 " + t.name());
  if (t.has_raw_data())
    return {t.raw_data().begin(), t.raw_data().end()};
  vector<int8_t> values;
  for (auto v : t.int32_data()) {
    require(v >= -128 && v <= 127, "invalid INT8 " + t.name());
    values.push_back(v);
  }
  return values;
}

struct Quantization {
  float scale;
  int zero;
};

struct Importer {
  onnx::ModelProto model;
  std::map<string, const Tensor *> constants;
  std::map<string, const Node *> source;
  std::map<string, vector<const Node *>> users;
  std::map<string, RankedTensorType> types;
  std::map<string, Value> values;
  OpBuilder b;
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "flint"};

  explicit Importer(MLIRContext &ctx) : b(&ctx) {}

  const Tensor &constant(const string &name) {
    require(constants.count(name), "expected initializer " + name);
    return *constants.at(name);
  }

  Quantization calibration(const Node &q, bool bias = false) {
    require(q.input_size() == 3, "expected static quantization at " + q.name());
    auto &s = constant(q.input(1));
    auto &z = constant(q.input(2));
    auto scalar = [](const Tensor &t) {
      return !t.dims_size() || (t.dims_size() == 1 && t.dims(0) == 1);
    };
    require(scalar(s) && scalar(z) && s.data_type() == Tensor::FLOAT &&
                z.data_type() == (bias ? Tensor::INT32 : Tensor::INT8),
            "expected scalar quantization at " + q.name());
    auto scale = onnx::ParseData<float>(&s);
    require(scale.size() == 1 && scale[0] > 0 && std::isfinite(scale[0]), "invalid scale " + s.name());
    if (bias) {
      require(onnx::ParseData<int32_t>(&z) == vector<int32_t>{0}, "expected zero bias offset");
      return {scale[0], 0};
    }
    auto zero = bytes(z);
    require(zero.size() == 1, "invalid zero point " + z.name());
    return {scale[0], zero[0]};
  }

  // Push Q through value selection. Reuse a route only when both the source
  // and calibration match. Arithmetic remains a boundary for table evaluation.
  void normalizeRoutes() {
    auto &graph = *model.mutable_graph();
    google::protobuf::RepeatedPtrField<Node> original;
    original.Swap(graph.mutable_node());
    for (auto &n : original)
      for (auto &y : n.output())
        source[y] = &n;
    std::map<std::tuple<string, float, int>, string> routes;
    for (const Node &q : original) {
      if (!is(q, "QuantizeLinear") || !source.count(q.input(0)) ||
          !is(*source.at(q.input(0)), "Concat")) {
        *graph.add_node() = q;
        continue;
      }
      auto quant = calibration(q);
      std::function<string(const string &, string)> emit = [&](const string &x, string y) {
        if (y.empty()) {
          auto key = std::make_tuple(x, quant.scale, quant.zero);
          y = "flint_route_" + std::to_string(routes.size());
          auto inserted = routes.emplace(key, y);
          if (!inserted.second)
            return inserted.first->second;
          require(!source.count(y) && !constants.count(y) && graph.input(0).name() != y,
                  "reserved tensor name " + y);
        }
        const Node *n = source.count(x) ? source.at(x) : nullptr;
        Node copy;
        if (n && (is(*n, "Concat") || is(*n, "MaxPool") ||
                  (is(*n, "Resize") && attr(*n, "mode").s() == "nearest"))) {
          copy = *n;
          int count = is(*n, "Concat") ? n->input_size() : 1;
          for (int i = 0; i < count; ++i)
            copy.set_input(i, emit(n->input(i), ""));
        } else {
          copy = q;
          copy.set_input(0, x);
        }
        copy.set_name(y);
        copy.set_output(0, y);
        graph.add_node()->Swap(&copy);
        return y;
      };
      emit(q.input(0), q.output(0));
    }
    source.clear();
    onnx::shape_inference::InferShapes(model);
  }

  void convolution(const Node &n) {
    const auto &uses = users[n.output(0)];
    require(is(n, "Conv") && n.input_size() == 3 && uses.size() == 1 && uses[0] &&
                is(*uses[0], "QuantizeLinear"), "expected a static QDQ convolution at " + n.name());
    auto dq = [&](int i) -> const Node & {
      auto &d = *source.at(n.input(i));
      require(is(d, "DequantizeLinear"), "expected dequantization at " + n.name());
      return d;
    };
    auto &q = *uses.front();
    auto xq = calibration(dq(0)), wq = calibration(dq(1)), bq = calibration(dq(2), true);
    auto yq = calibration(q);
    const auto &w = constant(dq(1).input(0)), &bias = constant(dq(2).input(0));
    auto strides = ints(n, "strides", {1, 1});
    auto pads = ints(n, "pads", {0, 0, 0, 0});
    auto &pad = attr(n, "auto_pad");
    float scale = xq.scale * wq.scale;
    require(w.dims_size() == 4 && bias.data_type() == Tensor::INT32 &&
                bias.dims_size() == 1 && bias.dims(0) == w.dims(0) &&
                std::abs(scale - bq.scale) <= 1e-6 * bq.scale &&
                strides.size() == 2 && strides[0] == strides[1] &&
                (!attr(n, "group").has_i() || attr(n, "group").i() == 1) &&
                ints(n, "dilations", {1, 1}) == vector<int64_t>{1, 1} &&
                (pad.name().empty() || pad.s() == "NOTSET"), "unsupported convolution at " + n.name());
    auto weights = bytes(w);
    auto biases = onnx::ParseData<int32_t>(&bias);
    vector<int64_t> shape(w.dims().begin(), w.dims().end());
    require(llvm::all_of(shape, [](auto d) { return d > 0 && d <= 65535; }) &&
                uint64_t(shape[0]) * shape[1] * shape[2] * shape[3] == weights.size() &&
                biases.size() == size_t(shape[0]), "invalid convolution initializer at " + n.name());
    auto weightsAttr = DenseIntElementsAttr::get(RankedTensorType::get(shape, b.getI8Type()),
                                                 ArrayRef<int8_t>(weights));
    auto biasAttr = DenseIntElementsAttr::get(RankedTensorType::get({shape[0]}, b.getI32Type()),
                                              ArrayRef<int32_t>(biases));
    const auto &y = q.output(0);
    values[y] = b.create<ConvOp>(b.getUnknownLoc(), types.at(y), y, values.at(dq(0).input(0)),
                                weightsAttr, biasAttr, pads, strides[0], xq.zero, wq.zero, yq.zero,
                                APFloat(scale / yq.scale), DenseIntElementsAttr());
  }

  // Evaluate the actual ONNX expression on the entire code domain. In
  // particular, keep both rounding steps on either side of an activation.
  DenseIntElementsAttr evaluate(onnx::ModelProto &sub, const vector<string> &inputs, const string &y) {
    auto &graph = *sub.mutable_graph();
    int rows = inputs.size() == 1 ? 1 : 256;
    int64_t shape[] = {1, 1, rows, 256};
    auto declare = [&](onnx::ValueInfoProto *v, const string &name) {
      v->set_name(name);
      auto type = v->mutable_type()->mutable_tensor_type();
      type->set_elem_type(Tensor::INT8);
      for (auto d : shape)
        type->mutable_shape()->add_dim()->set_dim_value(d);
    };
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    vector<const char *> names;
    vector<vector<int8_t>> codes(inputs.size(), vector<int8_t>(rows * 256));
    vector<Ort::Value> feeds;
    for (size_t i = 0; i < inputs.size(); ++i) {
      declare(graph.add_input(), inputs[i]);
      names.push_back(inputs[i].c_str());
      auto &data = codes[i];
      for (int j = 0; j < rows * 256; ++j)
        data[j] = (i == 0 && rows == 256 ? j / 256 : j % 256) - 128;
      feeds.push_back(Ort::Value::CreateTensor<int8_t>(memory, data.data(), data.size(), shape, 4));
    }
    declare(graph.add_output(), y);
    sub.set_ir_version(model.ir_version());
    *sub.mutable_opset_import() = model.opset_import();
    string data = sub.SerializeAsString();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, data.data(), data.size(), options);
    const char *output = y.c_str();
    auto result = session.Run(Ort::RunOptions{}, names.data(), feeds.data(), feeds.size(), &output, 1);
    auto &table = result.front();
    require(table.GetTensorTypeAndShapeInfo().GetElementCount() == codes[0].size(),
            "unexpected lookup output shape at " + y);
    return DenseIntElementsAttr::get(RankedTensorType::get({rows, 256}, b.getI8Type()),
                                      ArrayRef<int8_t>(table.GetTensorData<int8_t>(), codes[0].size()));
  }

  void lookup(const Node &q) {
    auto yq = calibration(q);
    const auto &y = q.output(0);
    onnx::ModelProto sub;
    auto &g = *sub.mutable_graph();
    g.set_name("lookup");
    std::set<string> seen, params{q.input(1), q.input(2)};
    vector<string> inputs;
    std::function<void(const string &)> visit = [&](const string &name) {
      if (!seen.insert(name).second)
        return;
      auto &node = *source.at(name);
      if (is(node, "DequantizeLinear")) {
        calibration(node);
        if (!llvm::is_contained(inputs, node.input(0)))
          inputs.push_back(node.input(0));
        params.insert(node.input(1));
        params.insert(node.input(2));
      } else {
        require(is(node, "Sigmoid") || is(node, "Mul") || is(node, "Add"),
                "unsupported lookup input " + node.name());
        for (auto &x : node.input())
          visit(x);
      }
      *g.add_node() = node;
    };
    visit(q.input(0));
    *g.add_node() = q;
    for (auto &p : params)
      *g.add_initializer() = constant(p);
    auto &root = *source.at(q.input(0));
    auto loc = b.getUnknownLoc();
    auto type = types.at(y);
    if (inputs.size() == 1) {
      auto x = values.at(inputs.front());
      auto table = evaluate(sub, inputs, y);
      bool silu = is(root, "Mul") && root.input_size() == 2 && g.node_size() == 4 &&
                  is(g.node(1), "Sigmoid") && g.node(1).input(0) == g.node(0).output(0) &&
                  llvm::is_contained(root.input(), g.node(0).output(0));
      if (silu)
        values[y] = b.create<SiluOp>(loc, type, y, x, table);
      else
        values[y] = b.create<MapOp>(loc, type, y, x, table);
      return;
    }
    require(inputs.size() == 2 && is(root, "Add") && root.input_size() == 2,
            "unsupported quantized expression " + y);
    auto skip = source.at(root.input(0));
    if (!is(*skip, "DequantizeLinear"))
      skip = source.at(root.input(1));
    require(is(*skip, "DequantizeLinear"), "expected a linear residual input at " + y);
    if (skip->input(0) != inputs[0])
      std::swap(inputs[0], inputs[1]);
    double ratio = double(calibration(*skip).scale) / yq.scale;
    values[y] = b.create<AddOp>(loc, type, y, values.at(inputs[0]), values.at(inputs[1]),
                                evaluate(sub, inputs, y), APFloat(ratio));
  }

  void importNode(const Node &n) {
    const auto &y = n.output(0);
    if (n.op_type() == "Conv") {
      convolution(n);
      return;
    }
    if (!types.count(y) || values.count(y))
      return;
    auto type = types.at(y);
    auto loc = b.getUnknownLoc();
    if (is(n, "QuantizeLinear")) {
      if (n.input(0) == model.graph().input(0).name()) {
        calibration(n);
        values[y] = b.create<InputOp>(loc, type, y);
      } else {
        lookup(n);
      }
    } else if (is(n, "Concat") && attr(n, "axis").i() == 1) {
      SmallVector<Value> inputs;
      for (auto &x : n.input())
        inputs.push_back(values.at(x));
      values[y] = b.create<ConcatOp>(loc, type, y, inputs);
    } else if (is(n, "MaxPool") && ints(n, "kernel_shape") == vector<int64_t>{5, 5} &&
               ints(n, "pads") == vector<int64_t>(4, 2) &&
               ints(n, "strides", {1, 1}) == vector<int64_t>{1, 1} &&
               ints(n, "dilations", {1, 1}) == vector<int64_t>{1, 1}) {
      values[y] = b.create<PoolOp>(loc, type, y, values.at(n.input(0)));
    } else if (is(n, "Resize") && n.input_size() == 3 && attr(n, "mode").s() == "nearest" &&
               attr(n, "coordinate_transformation_mode").s() == "asymmetric" &&
               attr(n, "nearest_mode").s() == "floor" && is(*source.at(n.input(2)), "Constant") &&
               onnx::ParseData<float>(&attr(*source.at(n.input(2)), "value").t()) ==
                   vector<float>{1, 1, 2, 2}) {
      values[y] = b.create<ResizeOp>(loc, type, y, values.at(n.input(0)));
    } else {
      throw std::runtime_error("unsupported INT8 operator " + n.name());
    }
  }

  OwningOpRef<ModuleOp> run(StringRef data) {
    require(data.size() <= INT_MAX && model.ParseFromArray(data.data(), data.size()), "invalid ONNX model");
    auto &g = model.graph();
    require(g.input_size() == 1, "expected one graph input");
    for (auto &opset : model.opset_import())
      require(opset.domain() != "flint" && opset.domain() != "flint_isa", "reserved compiler domain");
    for (auto &n : g.node()) {
      require(n.domain() != "flint" && n.domain() != "flint_isa", "reserved compiler domain");
      require(n.input_size() || is(n, "Constant"), "expected node inputs at " + n.name());
      require(n.output_size(), "expected node outputs at " + n.name());
    }
    for (auto &v : g.initializer()) {
      require(v.data_location() != Tensor::EXTERNAL, "expected embedded ONNX initializers");
      require(v.name() != g.input(0).name(), "expected immutable initializers");
      constants[v.name()] = &v;
    }
    onnx::checker::check_model(model);
    normalizeRoutes();
    auto record = [&](const onnx::ValueInfoProto &v) {
      auto &t = v.type().tensor_type();
      if (t.elem_type() != Tensor::INT8 || constants.count(v.name()))
        return;
      auto &d = t.shape().dim();
      require(d.size() == 4 && d[0].dim_value() == 1, "expected static batch-one NCHW at " + v.name());
      types[v.name()] = RankedTensorType::get({d[1].dim_value(), d[2].dim_value(), d[3].dim_value()},
                                              b.getI8Type());
    };
    for (auto &v : g.value_info())
      record(v);
    for (auto &v : g.output()) {
      record(v);
      users[v.name()].push_back(nullptr);
    }
    for (auto &n : g.node()) {
      for (auto &y : n.output())
        source[y] = &n;
      for (auto &x : n.input())
        users[x].push_back(&n);
    }
    OwningOpRef<ModuleOp> module = ModuleOp::create(b.getUnknownLoc());
    b.setInsertionPointToStart(module->getBody());
    for (auto &n : g.node()) {
      try {
        importNode(n);
      } catch (const std::out_of_range &) {
        throw std::runtime_error("missing operand or shape at " + n.name());
      }
    }
    SmallVector<Value> heads;
    for (Operation &op : module->getBody()->getOperations()) {
      if (!op.use_empty())
        continue;
      require(isa<ConvOp>(op), "expected terminal INT8 convolutions");
      heads.push_back(op.getResult(0));
    }
    require(heads.size() == 3, "expected three terminal INT8 convolutions");
    b.create<OutputOp>(b.getUnknownLoc(), heads);
    return module;
  }
};
} // namespace

OwningOpRef<ModuleOp> importModel(MLIRContext &ctx, StringRef data) {
  return Importer(ctx).run(data);
}
} // namespace flint
