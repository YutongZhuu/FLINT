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
    subprocess.run([os.getenv("CXX", "clang++"), "-std=c++17", "-O3", "-shared",
                    "-fPIC", "-Wno-unknown-pragmas", "-DFLINT_MAC_TEST_IO",
                    "hw/hls/MacInt8.cpp", "-o", lib], check=True)
    kernels = ct.CDLL(str(lib))
    fn = kernels.mac_i8
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 14 + [ct.c_uint32] + [ct.c_int] * 5 + [ct.c_uint32]
    words = (ct.c_uint64 * 4).in_dll(kernels, "mac_words")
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
        actual = np.bitwise_not(expected)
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
        dims = [n, c, h, w, m, *expected.shape[-2:], kh,
                attrs["pads"][1], attrs["pads"][0], *attrs["strides"]]
        sx, sw, sb, sy = [np.float32(params[v.input[1]].item()) for v in (xq, wq, bq, q)]
        xz, wz, bz, yz = [params[v.input[2]].item() for v in (xq, wq, bq, q)]
        assert bz == 0 and np.isclose(sx * sw, sb, rtol=1e-6, atol=0)
        multiplier = np.float32(sx * sw / sy).view(np.uint32)
        arrays = (x, weight, bias, actual)
        assert all(v.flags.c_contiguous and v.ctypes.data % 4 == 0 for v in arrays)
        words[:] = [0] * 4
        fn(*(v.ctypes.data for v in arrays), *dims, xz, wz, int(multiplier), yz, -1, -1, 0, 0, 0)
        np.testing.assert_array_equal(actual, expected, err_msg=node.name)
        # Every layer reads its constants once and writes its output once.
        assert [4 * v for v in words[1:]] == [v.nbytes for v in arrays[1:]], node.name
        input_bytes[kh] += 4 * words[0]
        total_bytes[kh] += 4 * sum(words)
        macs[kh] += expected.size * c * kh * kw
    assert counts == {1: 42, 3: 17, 6: 1}
    for k, limit in ((1, 11_571_200), (3, 6_246_400), (6, 1_228_800)):
        assert 0 < input_bytes[k] <= limit, (k, input_bytes[k], limit)
        print(f"Native {k}x{k} input_bytes={input_bytes[k]} total_bytes={total_bytes[k]} "
              f"MAC/byte={macs[k] / total_bytes[k]:.2f}")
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
