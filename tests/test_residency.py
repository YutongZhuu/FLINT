"""Drive the staged runtime and native HLS through the compiled plan's tensor ABI."""
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path("scripts/yolo").resolve()))
from plan_mac import DOMAIN, prepare


class Bucket(ct.Structure):
    _fields_ = [("device", ct.c_uint), ("host", ct.c_uint), ("ms", ct.c_double * 4)]


class Frame(ct.Structure):
    _fields_ = [("buckets", Bucket * 3), ("other", ct.c_uint),
                ("uploads", ct.c_uint64), ("constants", ct.c_uint64),
                ("downloads", ct.c_uint64), ("local_in", ct.c_uint64),
                ("local_out", ct.c_uint64), ("planned", ct.c_uint)]


def bind(filename):
    lib = ct.CDLL(filename)
    lib.omTensorCreate.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int64), ct.c_int64, ct.c_int]
    lib.omTensorCreate.restype = ct.c_void_p
    lib.omTensorDestroy.argtypes = [ct.c_void_p]
    lib.flint_conv_i8.argtypes = [ct.c_void_p] * 13
    lib.flint_conv_i8.restype = None
    lib.flint_take_stats.restype = Frame
    return lib


def invoke(lib, arrays):
    tensors = []
    for a in arrays:
        assert a.flags.c_contiguous
        dims = (ct.c_int64 * a.ndim)(*a.shape)
        tensors.append(lib.omTensorCreate(a.ctypes.data, dims, a.ndim,
                                           onnx.helper.np_dtype_to_tensor_dtype(a.dtype)))
    lib.flint_conv_i8(*tensors)
    for t in tensors:
        lib.omTensorDestroy(t)


def replay(lib, calls, params, expected, worker, cpu=False):
    ports = (ct.c_uint64 * 4).in_dll(lib, "mac_words")
    ports[:] = [0] * 4
    lib.flint_set_mac_worker(worker)
    lib.flint_begin_frame(int(cpu))
    values = {**params, **expected}
    for call in calls:
        y = call.output[0]
        # Device-only values must work with poisoned host buffers.
        values[y] = np.bitwise_not(expected[y])
        invoke(lib, [values[y], *(values[k] for k in call.input)])
        if cpu or params[call.input[-1]][9] or os.getenv("FLINT_DISABLE_RESIDENCY"):
            np.testing.assert_array_equal(values[y], expected[y], err_msg=call.name)
    assert lib.flint_end_frame()
    stats = lib.flint_take_stats()
    if not cpu and stats.planned:
        assert 4 * ports[0] == 17_305_600
        assert 4 * ports[3] == 13_969_200
    assert not stats.other
    assert [(s.device, s.host) for s in stats.buckets] == [
        (0, n) if cpu else (n, 0) for n in (42, 17, 1)]
    print(f"PASS worker={worker} cpu={cpu} planned={stats.planned} "
          f"host={stats.uploads}+{stats.constants}+{stats.downloads} "
          f"sram={stats.local_in}/{stats.local_out}")
    return stats


def check_chain(lib):
    # Three ordinary calls, two device-only intermediates. A CPU-visible
    # branch can also tap the first result without disturbing its reader.
    from onnx import TensorProto as T, helper as h, numpy_helper
    shape = [1, 4, 1, 4]
    image = np.arange(16, dtype=np.int8).reshape(shape)
    init = {"w": np.eye(4, dtype=np.int8).reshape(4, 4, 1, 1),
            "b": np.ones(4, np.int32), "scale": np.array(1, np.float32),
            "z": np.array(0, np.int8), "bz": np.array(0, np.int32)}
    nodes = []
    for i in range(3):
        inputs = []
        for name in (f"x{i}", "w", "b"):
            key = f"{i}_{name}"
            nodes.append(h.make_node("DequantizeLinear",
                                     [name, "scale", "bz" if name == "b" else "z"], [key]))
            inputs.append(key)
        nodes.append(h.make_node("Conv", inputs, [f"c{i}"], name=f"conv{i}"))
        nodes.append(h.make_node("QuantizeLinear", [f"c{i}", "scale", "z"], [f"x{i+1}"]))

    def value(i):
        return h.make_tensor_value_info(f"x{i}", T.INT8, shape)

    for capacity, tap, split in ((8, False, False), (0, False, False),
                                 (8, True, False), (0, False, True)):
        if split:
            os.environ["TEST_SEPARATE_BANKS"] = "1"
        graph = h.make_graph(nodes, "chain", [value(0)], [value(3)] + ([value(1)] if tap else []),
                             [numpy_helper.from_array(v, k) for k, v in init.items()])
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
        graph = prepare(model, capacity).graph
        calls = [n for n in graph.node if n.domain == DOMAIN]
        values = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
        values["x0"] = image
        lib.flint_begin_frame(0)
        for call in calls:
            values[call.output[0]] = np.full(shape, -45, np.int8)
            invoke(lib, [values[call.output[0]], *(values[k] for k in call.input)])
        assert lib.flint_end_frame()
        stats = lib.flint_take_stats()
        assert stats.downloads == (48 if split else 32 if tap else 16)
        assert stats.uploads == (48 if split else 16)
        np.testing.assert_array_equal(values["x3"], image + 3)
        if tap:
            np.testing.assert_array_equal(values["x1"], image + 1)
        else:
            assert np.all(values["x1"] == (image + 1 if split else -45))
        # A stale SRAM/BO from the previous frame must never satisfy a read.
        lib.flint_begin_frame(0)
        invoke(lib, [values["x2"], *(values[k] for k in calls[1].input)])
        assert not lib.flint_end_frame()
        lib.flint_take_stats()
        os.environ.pop("TEST_SEPARATE_BANKS", None)
    print("PASS chained SRAM, forwarded DDR, CPU tap, separate banks and expired values")


def main():
    lib = bind(sys.argv[1])
    original = onnx.shape_inference.infer_shapes(onnx.load("models/yolov5n-int8.onnx"))
    graph = prepare(original).graph
    calls = [node for node in graph.node if node.domain == DOMAIN]
    params = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
    ref = original.graph
    info = {v.name: v for v in ref.value_info}
    for node in ref.node:
        if node.op_type == "QuantizeLinear":
            ref.output.append(info[node.output[0]])
    session = ort.InferenceSession(original.SerializeToString(), providers=["CPUExecutionProvider"])
    image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
    for index, data in enumerate((image, np.zeros_like(image))):
        expected = dict(zip((v.name for v in session.get_outputs()),
                            session.run(None, {ref.input[0].name: data})))
        for worker in (0, 1):
            stats = replay(lib, calls, params, expected, worker)
            assert stats.planned == 60
            assert stats.constants == (1_883_956 if not index else 0)
            assert (stats.uploads, stats.downloads) == (14_438_400, 13_969_200)
            assert stats.local_in > 0
    os.environ["FLINT_DISABLE_RESIDENCY"] = "1"
    baseline = replay(lib, calls, params, expected, 0)
    assert (baseline.uploads, baseline.constants, baseline.downloads) == (
        18_124_800, 1_883_956, 13_969_200)
    del os.environ["FLINT_DISABLE_RESIDENCY"]
    os.environ["TEST_MAC_FAILURE"] = "1"
    lib.flint_begin_frame(0)
    call = calls[0]
    invoke(lib, [np.empty_like(expected[call.output[0]]),
                 *({**expected, **params}[k] for k in call.input)])
    assert not lib.flint_end_frame()
    del os.environ["TEST_MAC_FAILURE"]
    replay(lib, calls, params, expected, 0, cpu=True)
    check_chain(lib)


if __name__ == "__main__":
    main()
