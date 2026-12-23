#!/usr/bin/env python3
"""Replay each quantized convolution on its ONNX Runtime input."""
import ast
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from native_engine import Engine
from scripts.npu.isa import CONV_PARAMS, Command, Op
from scripts.yolo.calibrate import fit
from scripts.yolo.postprocess_yolo import NAMES


def replay(model, image):
    # Expose quantized activations on either side of each convolution.
    graph = model.graph
    info = {v.name: v for v in graph.value_info}
    source = {name: n for n in graph.node for name in n.output}
    quantizers = {n.input[0]: n for n in graph.node if n.op_type == "QuantizeLinear"}
    params = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
    for q in quantizers.values():
        graph.output.append(info[q.output[0]])
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    values = dict(zip((v.name for v in session.get_outputs()),
                      session.run(None, {graph.input[0].name: image})))

    engine = Engine(256)
    counts = {1: 0, 3: 0, 6: 0}
    input_bytes = dict.fromkeys(counts, 0)
    total_bytes = dict.fromkeys(counts, 0)
    macs = dict.fromkeys(counts, 0)
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        xq, wq, bq = [source[v] for v in node.input]
        q = quantizers[node.output[0]]
        x, weight, bias = values[xq.input[0]], params[wq.input[0]], params[bq.input[0]]
        expected = values[q.output[0]]
        assert x.dtype == weight.dtype == expected.dtype == np.int8
        assert bias.dtype == np.int32
        n, c, h, w = x.shape
        m, wc, kh, kw = weight.shape
        assert kh == kw and wc == c and bias.size == m
        counts[kh] += 1
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        assert attrs["group"] == 1 and attrs["dilations"] == [1, 1]
        if kh == 1:
            assert attrs["strides"] == [1, 1] and attrs["pads"] == [0] * 4
            assert expected.shape == (n, m, h, w)
        assert n == 1 and attrs["strides"][0] == attrs["strides"][1]
        cmd = Command(Op.CONV, 0, x.nbytes, c, h, w, m=m, oh=expected.shape[2],
                      ow=expected.shape[3], k=kh, stride=attrs["strides"][0],
                      left=attrs["pads"][1], top=attrs["pads"][0])
        sx, sw, sb, sy = [np.float32(params[v.input[1]].item()) for v in (xq, wq, bq, q)]
        xz, wz, bz, yz = [params[v.input[2]].item() for v in (xq, wq, bq, q)]
        assert bz == 0 and np.isclose(sx * sw, sb, rtol=1e-6, atol=0)
        params_blob = (CONV_PARAMS.pack(xz, wz, yz, 0, np.float32(sx * sw / sy)) +
                       weight.tobytes() + bias.astype("<i4").tobytes())
        engine.check_conv(cmd, x[0], params_blob, expected[0])
        words = engine.words
        assert [4 * v for v in words[1:]] == [weight.nbytes, bias.nbytes + CONV_PARAMS.size,
                                                expected.nbytes], node.name
        input_bytes[kh] += 4 * words[0]
        total_bytes[kh] += 4 * sum(words)
        macs[kh] += expected.size * c * kh * kw
    assert counts == {1: 42, 3: 17, 6: 1}
    for k, limit in ((1, 11_571_200), (3, 6_246_400), (6, 1_228_800)):
        assert 0 < input_bytes[k] <= limit, (k, input_bytes[k], limit)
        print(f"FLINT_CONV kernel={k}x{k} layers={counts[k]} macs={macs[k]} "
              f"input_bytes={input_bytes[k]} total_bytes={total_bytes[k]} "
              f"mac_per_byte={macs[k] / total_bytes[k]:.3f}")
    print("FLINT_VERIFY stage=conv status=pass layers=60")


class TestYOLOLayers(unittest.TestCase):
    def test_correlated_rounding(self):
        # Each pair of inputs is identical. Independent rounding to zero
        # would discard both filters, even though their sums are near ±1.
        x = np.array([[30., 30.], [32., 32.]])
        weights = np.array([[.49, -.49], [.49, -.49]])
        bias = np.array([2., -3.])
        codes, offset = fit(x, x @ weights + bias, weights, bias)
        np.testing.assert_array_equal(codes.sum(axis=1), [1, -1])
        np.testing.assert_array_equal(offset, [1, -2])

    def test_convolutions(self):
        model = onnx.load("models/yolov5n-int8.onnx")
        names = ast.literal_eval(next(p.value for p in model.metadata_props if p.key == "names"))
        self.assertEqual(names, dict(enumerate(NAMES)))
        image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
        replay(onnx.shape_inference.infer_shapes(model), image)
