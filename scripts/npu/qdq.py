"""Recognize static QDQ convolutions and tabulate private SiLU chains."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper

FLINT_DOMAIN = "flint"
CONV_I8 = "conv_i8"


def is_flint_conv(node):
    return node.domain == FLINT_DOMAIN and node.op_type == CONV_I8


@dataclass
class Layer:
    operands: list
    result: str
    geometry: tuple
    lut: tuple = ()


def scalar_int8(q, params):
    return (q.op_type == "QuantizeLinear" and not q.domain and len(q.input) == 3 and
            all(v in params and params[v].shape in [(), (1,)] for v in q.input[1:]) and
            params[q.input[1]].dtype == np.float32 and params[q.input[2]].dtype == np.int8 and
            np.isfinite(params[q.input[1]].item()) and params[q.input[1]].item() > 0)


def quantize_routes(model):
    """Move scalar quantization through value selection, stopping at arithmetic."""
    model = deepcopy(model)
    graph = model.graph
    params = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    source = {v: n for n in graph.node for v in n.output}
    names = set(source) | set(params) | {v.name for v in graph.input}
    nodes, emitted = [], {}

    def emit(x, q, result=None):
        # Q(max(a,b)) == max(Q(a),Q(b)) for a positive scale. Concat
        # and nearest Resize only select values. Different calibrations
        # on a fork must produce distinct values, even for the same x.
        key = (x, *(params[v].item() for v in q.input[1:]))
        if result is None:
            if key in emitted:
                return emitted[key]
            result = f"flint_route_{len(emitted)}"
            if result in names:
                raise ValueError(f"reserved tensor name {result}")
            emitted[key] = result
        node = source.get(x)
        if node and not node.domain and len(node.output) == 1 and (
                node.op_type in ("Concat", "MaxPool") or
                (node.op_type == "Resize" and
                 {a.name: a.s for a in node.attribute}.get("mode") == b"nearest" and
                 all(a.s != b"tf_crop_and_resize" for a in node.attribute))):
            copy = deepcopy(node)
            for i in range(len(node.input) if node.op_type == "Concat" else 1):
                copy.input[i] = emit(node.input[i], q)
        else:
            copy = deepcopy(q)
            copy.input[0] = x
        copy.name = copy.output[0] = result
        nodes.append(copy)
        return result

    for n in graph.node:
        if (scalar_int8(n, params) and n.input[0] in source and
                source[n.input[0]].op_type == "Concat"):
            emit(n.input[0], n, n.output[0])
        else:
            nodes.append(n)
    del graph.node[:]
    graph.node.extend(nodes)
    # lower_convs prunes obsolete float paths after checking CPU taps.
    return onnx.shape_inference.infer_shapes(model)


def lower_convs(graph, types, params):
    """Represent each static per-tensor QDQ convolution as one internal node."""
    source = {v: node for node in graph.node for v in node.output}
    uses = defaultdict(list)
    for node in graph.node:
        for v in node.input:
            uses[v].append(node)
    outputs = {v.name for v in graph.output}
    layers = []
    nodes = []
    for node in graph.node:
        if node.op_type != "Conv":
            nodes.append(node)
            continue
        if node.domain or len(node.input) != 3 or node.output[0] in outputs:
            raise ValueError(f"expected a static QDQ convolution at {node.name}")
        dq = [source[v] for v in node.input]
        q, = uses[node.output[0]]
        if (any(d.op_type != "DequantizeLinear" or len(d.input) != 3 for d in dq)
                or q.op_type != "QuantizeLinear" or len(q.input) != 3):
            raise ValueError(f"unrecognized quantization at {node.name}")
        x, w, b = (d.input[0] for d in dq)
        y = q.output[0]
        operands = [v for d in dq for v in d.input] + list(q.input[1:])
        if (not all(v in params for v in operands[1:]) or
                any(params[d.input[i]].shape not in [(), (1,)] for d in [*dq, q] for i in (1, 2)) or
                any(params[d.input[1]].dtype != np.float32 for d in [*dq, q]) or
                any(params[d.input[2]].dtype != np.int8 for d in [dq[0], dq[1], q]) or
                params[dq[2].input[2]].dtype != np.int32 or
                types[x][0] != T.INT8 or types[y][0] != T.INT8 or
                params[w].dtype != np.int8 or params[b].dtype != np.int32):
            raise ValueError(f"expected constant INT8 weights and scalar quantization at {node.name}")
        n, c, h, width = types[x][1]
        m, wc, k, kw = params[w].shape
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        sh, sw = attrs.get("strides", [1, 1])
        top, left, bottom, right = attrs.get("pads", [0] * 4)
        oh, ow = (h + top + bottom - k) // sh + 1, (width + left + right - kw) // sw + 1
        if (attrs.get("group", 1) != 1 or attrs.get("dilations", [1, 1]) != [1, 1] or
                attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or k != kw or c != wc or
                k not in (1, 3, 6) or types[y][1] != (n, m, oh, ow) or
                min(n, c, h, width, m, oh, ow) < 1 or params[b].shape != (m,)):
            raise ValueError(f"unsupported convolution at {node.name}")
        layers.append(Layer(operands, y, (left, top, sh, sw)))
        nodes.append(helper.make_node(CONV_I8, operands, [y], domain=FLINT_DOMAIN, name=node.name))

    # Keep graph outputs and every live CPU path, including residuals and taps.
    live = set(outputs)
    kept = []
    replaced = {a.result for a in layers}
    for node in reversed(nodes):
        if node.op_type == "QuantizeLinear" and node.output[0] in replaced:
            continue
        if live.intersection(node.output):
            kept.append(node)
            live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(kept))
    if len(layers) != sum(is_flint_conv(n) for n in graph.node):
        raise ValueError("unreachable convolution in graph")
    return layers


def lower_silu(model, layers, params, types):
    """Tabulate DQ -> x * sigmoid(x) -> Q when its inner values are private."""
    graph = model.graph
    uses = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            uses[name].append(node)
    for output in graph.output:
        uses[output.name].append(None)

    def only(name, op):
        users = uses[name]
        if len(users) == 1 and users[0] and users[0].op_type == op and not users[0].domain:
            return users[0]
        return None

    matches, nodes, constants = [], [], set()
    calls = [n for n in graph.node if is_flint_conv(n)]
    for call, layer in zip(calls, layers):
        dq = only(layer.result, "DequantizeLinear")
        if dq is None or list(dq.input) != [layer.result, *layer.operands[9:11]]:
            continue
        x = dq.output[0]
        pair = uses[x]
        if len(pair) != 2 or any(n is None or n.domain for n in pair):
            continue
        mul, sig = sorted(pair, key=lambda n: n.op_type)
        if (mul.op_type != "Mul" or sig.op_type != "Sigmoid" or
                only(sig.output[0], "Mul") is not mul or
                set(mul.input) != {x, sig.output[0]}):
            continue
        q = only(mul.output[0], "QuantizeLinear")
        if (q is None or not scalar_int8(q, params) or q.input[0] != mul.output[0] or
                types[q.output[0]] != types[layer.result]):
            continue
        matches.append((call, layer, q.output[0]))
        nodes.extend([dq, sig, mul, q])
        constants.update([*dq.input[1:], *q.input[1:]])

    if not matches:
        return
    # Evaluate the actual quantizers on all possible *rounded* convolution
    # results. This preserves both rounding steps and the two zero points.
    inputs = [helper.make_tensor_value_info(l.result, T.INT8, [256]) for _, l, _ in matches]
    outputs = [helper.make_tensor_value_info(y, T.INT8, [256]) for _, _, y in matches]
    subgraph = helper.make_graph(nodes, "silu", inputs, outputs,
                                 [v for v in graph.initializer if v.name in constants])
    submodel = helper.make_model(subgraph, opset_imports=model.opset_import,
                                 ir_version=model.ir_version)
    session = ort.InferenceSession(submodel.SerializeToString(), providers=["CPUExecutionProvider"])
    tables = session.run(None, {v.name: np.arange(-128, 128, dtype=np.int8) for v in inputs})
    removed = {n.output[0] for n in nodes}
    kept = [n for n in graph.node if n.output[0] not in removed]
    for (call, layer, y), table in zip(matches, tables):
        call.output[0] = layer.result = y
        layer.lut = tuple(table.view("<i4"))
    del graph.node[:]
    graph.node.extend(kept)


def lower_mac_graph(model):
    """Normalize the quantized graph before command selection."""
    if (any(opset.domain == FLINT_DOMAIN for opset in model.opset_import) or
            any(n.domain == FLINT_DOMAIN for n in model.graph.node)):
        raise ValueError(f"reserved compiler domain {FLINT_DOMAIN}")
    model = quantize_routes(model)
    graph = model.graph
    params = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    if any(v.name in params for v in graph.input):
        raise ValueError("expected the original graph with immutable initializers")
    types = {v.name: (v.type.tensor_type.elem_type,
                      tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
             for v in [*graph.input, *graph.value_info, *graph.output]}
    layers = lower_convs(graph, types, params)
    lower_silu(model, layers, params, types)
    if layers:
        model.opset_import.append(helper.make_opsetid(FLINT_DOMAIN, 1))
    return model, layers, types, params
