#!/usr/bin/env python3
"""Plan static INT8 transfers before ONNX-MLIR lowers custom ops to krnl.call."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from math import prod
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

DOMAIN = "ai.flint"
CALL = "flint_conv_i8"
SRAM_WORDS = 65536  # MacInt8.h, per compute unit
VERSION = 2


@dataclass
class Layer:
    name: str
    operands: list
    result: str
    geometry: tuple
    passes: int


def lower_convs(graph, types, params):
    """Retain the existing per-tensor QDQ ABI. Only constant filters are cacheable."""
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
        depth = c * k * k // 4
        block = 256 if depth <= 128 else 128 if depth <= 256 else 64
        layers.append(Layer(node.name, operands, y, (left, top, sh, sw),
                            (m + block - 1) // block))
        nodes.append(helper.make_node(CALL, operands, [y], domain=DOMAIN, name=node.name))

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
    if len(layers) != sum(n.domain == DOMAIN for n in graph.node):
        raise ValueError("unreachable convolution in graph")
    return layers


def placements(layers, host, sizes, capacity):
    """First fit over inclusive producer-to-last-use intervals, in packed words."""
    readers = defaultdict(list)
    producers = {}
    for i, layer in enumerate(layers):
        readers[layer.operands[0]].append(i)
        producers[layer.result] = i
    # A DDR tensor can still pass directly between two kernel calls.
    slots = {}
    active = []
    for i, layer in enumerate(layers):
        active = [(end, start, stop) for end, start, stop in active if end >= i]
        for name in (layer.operands[0], layer.result):
            if name in slots:
                continue
            slots[name] = -1
            if not readers[name] or (name in producers and name in host):
                continue
            if name not in producers and sum(layers[j].passes for j in readers[name]) < 2:
                continue
            words = (sizes[name] + 3) // 4
            offset = 0
            for _, start, stop in sorted(active, key=lambda entry: entry[1]):
                if offset + words <= start:
                    break
                offset = stop
            if offset + words <= capacity:
                slots[name] = offset
                active.append((readers[name][-1], offset, offset + words))
    ids = {name: i for i, name in enumerate(slots)}
    for i, layer in enumerate(layers):
        x, y = layer.operands[0], layer.result
        # Field order is shared with driver/mac_plan.h.
        yield (VERSION, i, ids[x], ids[y], slots[x], slots[y], len(readers[x]),
               len(readers[y]), int(x in producers), int(y in host), *layer.geometry)


def prepare(model, capacity=SRAM_WORDS):
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    params = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    if any(v.name in params for v in graph.input) or any(n.domain == DOMAIN for n in graph.node):
        raise ValueError("expected the original graph with immutable initializers")
    types = {v.name: (v.type.tensor_type.elem_type,
                      tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
             for v in [*graph.input, *graph.value_info, *graph.output]}
    layers = lower_convs(graph, types, params)
    host = {v.name for v in graph.output}
    host.update(v for node in graph.node if node.domain != DOMAIN for v in node.input)
    sizes = {v: prod(shape) for v, (_, shape) in types.items()}
    calls = [n for n in graph.node if n.domain == DOMAIN]
    plans = list(placements(layers, host, sizes, capacity))
    for node, plan in zip(calls, plans):
        key = f"flint_plan_{plan[1]}"
        if key in types or key in params:
            raise ValueError(f"reserved tensor name {key}")
        graph.initializer.append(numpy_helper.from_array(np.array(plan, np.int32), key))
        node.input.append(key)
    live = {v for n in graph.node for v in n.input} | {v.name for v in graph.output}
    for field in (graph.value_info, graph.initializer):
        keep = [v for v in field if v.name in live]
        del field[:]
        field.extend(keep)
    model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    planned = prepare(onnx.load(args.model))
    onnx.save(planned, args.output)
    print(f"Planned {sum(n.domain == DOMAIN for n in planned.graph.node)} MAC calls")
