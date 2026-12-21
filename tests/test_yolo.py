#!/usr/bin/env python3
"""Replay each quantized convolution on its ONNX Runtime input."""
import ast
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/yolo"))
from postprocess_yolo import NAMES


def replay(model, image, folder):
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

    lib = folder / "kernels.so"
    sources = [f"hw/hls/Conv{k}Int8Kernel.cpp" for k in ("1x1", "3x3", "6x6Stem")]
    subprocess.run([os.getenv("CXX", "clang++"), "-std=c++17", "-O3", "-shared",
                    "-fPIC", "-Wno-unknown-pragmas", *sources, "-o", lib], check=True)
    kernels = ct.CDLL(str(lib))
    counts = {1: 0, 3: 0, 6: 0}
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        xq, wq, bq = [source[v] for v in node.input]
        q = quantizers[node.output[0]]
        x, weight, bias = values[xq.input[0]], params[wq.input[0]], params[bq.input[0]]
        expected = values[q.output[0]]
        actual = np.bitwise_not(expected)
        assert x.dtype == weight.dtype == expected.dtype == np.int8
        assert bias.dtype == np.int32
        n, c, h, w = x.shape
        m, wc, kh, kw = weight.shape
        assert kh == kw and wc == c and bias.size == m
        counts[kh] += 1
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        assert attrs["group"] == 1 and attrs["dilations"] == [1, 1]
        dims = [n, c, h, w, m]
        if kh == 1:
            assert attrs["strides"] == [1, 1] and attrs["pads"] == [0] * 4
            assert expected.shape == (n, m, h, w)
        else:
            dims.extend([*expected.shape[-2:], attrs["pads"][1], attrs["pads"][0],
                         *attrs["strides"]])
        sx, sw, sb, sy = [np.float32(params[v.input[1]].item()) for v in (xq, wq, bq, q)]
        xz, wz, bz, yz = [params[v.input[2]].item() for v in (xq, wq, bq, q)]
        assert bz == 0 and np.isclose(sx * sw, sb, rtol=1e-6, atol=0)
        multiplier = np.float32(sx * sw / sy).view(np.uint32)
        fn = {1: kernels.conv1x1_i8_kernel, 3: kernels.conv3x3_i8_kernel,
              6: kernels.conv6x6_stem_i8_kernel}[kh]
        fn.restype = None
        fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * len(dims) + [
            ct.c_int, ct.c_int, ct.c_uint32, ct.c_int]
        arrays = (x, weight, bias, actual)
        assert all(v.flags.c_contiguous and v.ctypes.data % 4 == 0 for v in arrays)
        fn(*(v.ctypes.data for v in arrays), *dims, xz, wz, int(multiplier), yz)
        np.testing.assert_array_equal(actual, expected, err_msg=node.name)
    assert counts == {1: 42, 3: 17, 6: 1}
    print("PASS all 60 native INT8 convolutions against ONNX Runtime")


def main():
    os.chdir(ROOT)
    model = onnx.load("models/yolov5n-int8.onnx")
    names = ast.literal_eval(next(p.value for p in model.metadata_props if p.key == "names"))
    assert names == dict(enumerate(NAMES))
    print("PASS all 80 class labels")
    image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
    with tempfile.TemporaryDirectory() as tmp:
        replay(onnx.shape_inference.infer_shapes(model), image, Path(tmp))


if __name__ == "__main__":
    main()
