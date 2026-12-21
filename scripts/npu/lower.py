"""Lower the static quantized region between input quantization and detection."""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T, helper, numpy_helper

from scripts.yolo.plan_mac import CALL, DOMAIN, lower_mac_graph, scalar_int8
from .isa import ADD_PARAMS, CONV_PARAMS, Op


@dataclass(frozen=True)
class Layer:
    op: Optional[Op]  # None is a channel concat, resolved by memory placement.
    inputs: tuple
    out: str
    params: int = 0
    k: int = 0
    stride: int = 0
    left: int = 0
    top: int = 0


@dataclass
class Graph:
    image: str
    outputs: tuple
    shapes: dict
    layers: list
    constants: bytes


def session(model):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


def encode_add(table, ratio):
    """Find an exact signed multiply, table bias and shift for all code pairs.

    For target t, require t*2^s <= x*mul + bias[y] < (t+1)*2^s.
    Saturation removes one bound for t=-128 or t=127. Intersect the
    intervals from all x for each y. This includes the original zero
    points, floating-point SiLU and nearest-even ties in the bias table.
    """
    codes = np.arange(-128, 128, dtype=np.int64)[:, None]
    target = table.reshape(256, 256).astype(np.int64)
    for shift in range(24):
        mul = round(ratio * (1 << shift))
        if abs(mul) * 128 >= 1 << 31:
            break
        scaled = codes * mul
        bound = (1 << 31) - 1 - 128 * abs(mul)
        lo = np.where(target == -128, -bound, (target << shift) - scaled).max(axis=0)
        hi = np.where(target == 127, bound, ((target + 1) << shift) - 1 - scaled).min(axis=0)
        bias = np.clip(0, lo, hi)
        if np.all(lo <= hi) and np.max(np.abs(bias)) <= bound:
            actual = np.clip((scaled + bias) >> shift, -128, 127)
            if np.array_equal(actual, target):
                return ADD_PARAMS.pack(mul, shift, *bias)
    raise ValueError("no exact INT32 ADD encoding for these calibrations")


def lookup(model, q, source, params):
    """Evaluate all code combinations for a unary map or SiLU residual add."""
    nodes, inputs, initializers = {}, [], set()

    def visit(name):
        if name in nodes:
            return
        n = source[name]
        if n.op_type == "DequantizeLinear" and not n.domain:
            x = n.input[0]
            if x not in inputs:
                inputs.append(x)
            initializers.update(n.input[1:])
        elif n.op_type in ("Sigmoid", "Mul", "Add") and not n.domain:
            for x in n.input:
                visit(x)
        else:
            raise ValueError(f"unsupported lookup input {n.name}")
        nodes[name] = n

    visit(q.input[0])
    initializers.update(q.input[1:])
    if not scalar_int8(q, params) or len(inputs) not in (1, 2) or (
            len(inputs) == 2 and source[q.input[0]].op_type != "Add"):
        raise ValueError(f"unsupported quantized expression {q.name}")
    codes = np.arange(-128, 128, dtype=np.int8)
    grids = [codes] if len(inputs) == 1 else np.meshgrid(codes, codes, indexing="ij")
    feeds = {name: grid.reshape(1, 1, -1, 256) for name, grid in zip(inputs, grids)}
    shape = list(feeds[inputs[0]].shape)
    sub = helper.make_graph([*nodes.values(), q], "lookup",
                            [helper.make_tensor_value_info(x, T.INT8, shape) for x in inputs],
                            [helper.make_tensor_value_info(q.output[0], T.INT8, shape)],
                            [v for v in model.graph.initializer if v.name in initializers])
    table, = session(helper.make_model(sub, opset_imports=model.opset_import,
                                       ir_version=model.ir_version)).run(None, feeds)
    if len(inputs) == 1:
        return tuple(inputs), table.tobytes()
    add = source[q.input[0]]
    skip = source[add.input[0]]
    if skip.op_type != "DequantizeLinear":
        skip = source[add.input[1]]
        inputs.reverse()
        table = table.reshape(256, 256).T
    if skip.op_type != "DequantizeLinear" or skip.input[0] != inputs[0]:
        raise ValueError("expected a linear residual input")
    ratio = params[skip.input[1]].item() / params[q.input[1]].item()
    return tuple(inputs), encode_add(table, ratio)


def lower(original):
    model, convs, types, params = lower_mac_graph(original)
    graph = model.graph
    descriptors = {conv.result: conv for conv in convs}
    source = {y: n for n in graph.node for y in n.output}
    shapes = {}
    for name, (dtype, shape) in types.items():
        if dtype != T.INT8 or name not in source:
            continue
        if len(shape) != 4 or shape[0] != 1 or min(shape) <= 0:
            raise ValueError(f"expected a static batch-one NCHW activation at {name}")
        shapes[name] = shape[1:]
    layers, constants = [], bytearray()
    image, = [n.output[0] for n in graph.node if scalar_int8(n, params)
              and n.input[0] == graph.input[0].name]
    for node in graph.node:
        y = node.output[0]
        if y not in shapes or y == image:
            continue
        x = node.input[0]
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.domain == DOMAIN and node.op_type == CALL:
            xs, xz, w, ws, wz, b, bs, bz, ys, yz = [params[v] for v in node.input[1:]]
            left, top, sh, sw = descriptors[y].geometry
            lut = descriptors[y].lut
            scale = np.float32(xs.item()) * np.float32(ws.item())
            m, c, k, kw = w.shape
            if (len(lut) not in (0, 64) or sh != sw or k != kw or
                    c != shapes[x][0] or m != shapes[y][0] or bz.item() or
                    not np.isclose(scale, bs.item(), rtol=1e-6, atol=0)):
                raise ValueError(f"unsupported MAC descriptor {node.name}")
            layers.append(Layer(Op.CONV, (x,), y, len(constants), k, sh, left, top))
            constants.extend(CONV_PARAMS.pack(xz.item(), wz.item(), yz.item(), bool(lut),
                                              scale / np.float32(ys.item())))
            constants.extend(w.tobytes())
            constants.extend(b.astype("<i4").tobytes())
            constants.extend(np.asarray(lut, dtype="<i4").tobytes())
        elif node.op_type == "QuantizeLinear":
            inputs, data = lookup(model, node, source, params)
            if any(shapes[v] != shapes[y] for v in inputs):
                raise ValueError(f"unsupported broadcast {node.name}")
            layers.append(Layer(Op.ADD if len(inputs) == 2 else Op.MAP, inputs, y, len(constants)))
            constants.extend(data)
        elif node.op_type == "Concat" and attrs.get("axis") == 1:
            layers.append(Layer(None, tuple(node.input), y))
        elif (node.op_type == "MaxPool" and attrs["kernel_shape"] == [5, 5] and
              attrs["pads"] == [2] * 4 and attrs["strides"] == [1, 1] and
              attrs.get("dilations", [1, 1]) == [1, 1] and shapes[x] == shapes[y]):
            layers.append(Layer(Op.MAXPOOL, (x,), y))
        elif (node.op_type == "Resize" and attrs["mode"] == b"nearest" and
              attrs["coordinate_transformation_mode"] == b"asymmetric" and
              attrs["nearest_mode"] == b"floor" and len(node.input) == 3 and
              source[node.input[2]].op_type == "Constant" and
              np.array_equal(numpy_helper.to_array(source[node.input[2]].attribute[0].t),
                             [1, 1, 2, 2])):
            layers.append(Layer(Op.RESIZE, (x,), y))
        else:
            raise ValueError(f"unsupported INT8 operator {node.name}")

    # All terminal quantized convolutions are exported, in original graph order.
    used = {x for layer in layers for x in layer.inputs}
    outputs = tuple(l.out for l in layers if l.out not in used)
    if len(outputs) != 3 or any(source[y].op_type != CALL for y in outputs):
        raise ValueError("expected terminal INT8 convolutions")
    return Graph(image, outputs, shapes, layers, bytes(constants))
