"""Drive the staged runtime and native HLS through the compiled plan's tensor ABI."""
import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path("scripts/yolo").resolve()))
from plan_mac import DOMAIN, JOIN, prepare, quantize_routes


class Bucket(ct.Structure):
    _fields_ = [("device", ct.c_uint), ("host", ct.c_uint), ("ms", ct.c_double * 4)]


class Frame(ct.Structure):
    _fields_ = [("buckets", Bucket * 3), ("other", ct.c_uint),
                ("uploads", ct.c_uint64), ("constants", ct.c_uint64),
                ("downloads", ct.c_uint64), ("local_in", ct.c_uint64),
                ("local_out", ct.c_uint64), ("planned", ct.c_uint), ("silu", ct.c_uint)]


def bind(filename):
    lib = ct.CDLL(filename)
    lib.omTensorCreate.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int64), ct.c_int64, ct.c_int]
    lib.omTensorCreate.restype = ct.c_void_p
    lib.omTensorDestroy.argtypes = [ct.c_void_p]
    lib.flint_conv_i8.argtypes = [ct.c_void_p] * 13
    lib.flint_conv_i8.restype = None
    lib.flint_join_i8.argtypes = [ct.c_void_p] * 3
    lib.flint_join_i8.restype = None
    lib.flint_take_stats.restype = Frame
    return lib


def invoke(lib, arrays, join=False):
    tensors = []
    for a in arrays:
        assert a.flags.c_contiguous
        dims = (ct.c_int64 * a.ndim)(*a.shape)
        tensors.append(lib.omTensorCreate(a.ctypes.data, dims, a.ndim,
                                           onnx.helper.np_dtype_to_tensor_dtype(a.dtype)))
    (lib.flint_join_i8 if join else lib.flint_conv_i8)(*tensors)
    for t in tensors:
        lib.omTensorDestroy(t)


def replay(lib, calls, params, expected, worker, cpu=False):
    ports = (ct.c_uint64 * 4).in_dll(lib, "mac_words")
    ports[:] = [0] * 4
    lib.flint_set_mac_worker(worker)
    lib.flint_begin_frame(int(cpu))
    values = {**params, **expected}
    split = bool(os.getenv("TEST_SEPARATE_BANKS"))
    for call in calls:
        y = call.output[0]
        # Device-only values must work with poisoned host buffers.
        values[y] = np.bitwise_not(expected[y])
        join = call.op_type == JOIN
        invoke(lib, [values[y], *(values[k] for k in call.input)], join)
        plan = None if join else params[call.input[-1]]
        read = split if join else plan[9] or (split and plan[5] < 0)
        if cpu or read or os.getenv("FLINT_DISABLE_RESIDENCY"):
            np.testing.assert_array_equal(values[y], expected[y], err_msg=call.name)
        else:
            np.testing.assert_array_equal(values[y], np.bitwise_not(expected[y]), err_msg=call.name)
    assert lib.flint_end_frame()
    stats = lib.flint_take_stats()
    assert stats.silu == (0 if cpu else 49)
    if stats.planned:
        assert [4 * i for i in ports] == [15_513_600, 1_861_888, 22_068 + 49 * 256, 11_562_800]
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


def check_incomplete_join(lib, calls, params, expected):
    # In graph order the first joined buffer receives its second half first.
    # The complete tensor must remain unavailable until both halves land.
    join = next(n for n in calls if n.op_type == JOIN)
    producer = next(n for n in calls if n.output[0] == join.input[1])
    consumer = next(n for n in calls if n.input[0] == join.output[0])
    values = {**expected, **params}
    for second in (producer, consumer):
        lib.flint_begin_frame(0)
        for call in (producer, second):
            invoke(lib, [np.empty_like(expected[call.output[0]]), *(values[k] for k in call.input)])
            if call is producer and second is consumer:
                assert not lib.flint_frame_failed()
        assert not lib.flint_end_frame()
        lib.flint_take_stats()
    print("PASS rejected duplicate and incomplete channel slices")


def reference(model, observed):
    graph = model.graph
    graph.output.extend(v for v in graph.value_info if v.name in observed)
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])

    def run(data):
        return dict(zip((v.name for v in session.get_outputs()),
                        session.run(None, {graph.input[0].name: data})))
    return run


def check_silu_codes(lib):
    from onnx import TensorProto as T, helper as h, numpy_helper
    shape = [1, 4, 1, 256]
    x = np.stack([np.roll(np.arange(-128, 128, dtype=np.int8), i)
                  for i in range(4)]).reshape(shape)
    params = {"w": np.eye(4, dtype=np.int8).reshape(4, 4, 1, 1),
              "b": np.zeros(4, np.int32), "s": np.array(.0625, np.float32),
              "z": np.array(-7, np.int8), "ws": np.array(1, np.float32),
              "wz": np.array(0, np.int8), "bz": np.array(0, np.int32),
              "ys": np.array(.03125, np.float32), "yz": np.array(-100, np.int8)}
    nodes = [h.make_node("DequantizeLinear", ["x", "s", "z"], ["xf"]),
             h.make_node("DequantizeLinear", ["w", "ws", "wz"], ["wf"]),
             h.make_node("DequantizeLinear", ["b", "s", "bz"], ["bf"]),
             h.make_node("Conv", ["xf", "wf", "bf"], ["conv"]),
             h.make_node("QuantizeLinear", ["conv", "s", "z"], ["q"]),
             h.make_node("DequantizeLinear", ["q", "s", "z"], ["d"]),
             h.make_node("Sigmoid", ["d"], ["sig"]),
             h.make_node("Mul", ["sig", "d"], ["m"]),
             h.make_node("QuantizeLinear", ["m", "ys", "yz"], ["y"])]
    graph = h.make_graph(nodes, "codes", [h.make_tensor_value_info("x", T.INT8, shape)],
                         [h.make_tensor_value_info("y", T.INT8, shape)],
                         [numpy_helper.from_array(v, k) for k, v in params.items()])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    expected = reference(model, set())(x)["y"]
    planned = prepare(model).graph
    call, = planned.node
    args = {v.name: numpy_helper.to_array(v) for v in planned.initializer}
    args["x"] = x
    actual = np.bitwise_not(expected)
    invoke(lib, [actual, *(args[k] for k in call.input)])
    assert lib.flint_take_stats().silu == 1
    np.testing.assert_array_equal(actual, expected)
    # An external user of the pre-activation value forbids this rewrite.
    model.graph.output.append(h.make_tensor_value_info("d", T.FLOAT, shape))
    assert any(n.op_type == "Sigmoid" for n in prepare(model).graph.node)
    print("PASS all signed SiLU codes and a pre-activation graph output")


def main():
    lib = bind(sys.argv[1])
    check_silu_codes(lib)
    original = onnx.shape_inference.infer_shapes(onnx.load("models/yolov5n-int8.onnx"))
    graph = prepare(original).graph
    calls = [node for node in graph.node if node.domain == DOMAIN]
    params = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
    assert sum(n.op_type == "Sigmoid" for n in graph.node) == 8 + 3  # FP32 SiLU and detection
    assert sum(n.op_type == JOIN for n in calls) == 4
    observed = {n.output[0] for n in original.graph.node if n.op_type == "QuantizeLinear"}
    routed = reference(quantize_routes(original), observed | {n.output[0] for n in calls})
    golden = reference(original, observed)
    image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
    for index, data in enumerate((image, np.zeros_like(image),
                                  np.random.default_rng(42).random(image.shape, np.float32))):
        expected = routed(data)
        for name, value in golden(data).items():
            np.testing.assert_array_equal(expected[name], value, err_msg=name)
        for worker in (0, 1):
            stats = replay(lib, calls, params, expected, worker)
            assert stats.planned == 60
            assert stats.constants == (1_883_956 + 49 * 256 if not index else 0)
            assert (stats.uploads, stats.downloads) == (4_915_200, 5_828_400)
            assert (stats.local_in, stats.local_out) == (3_532_800, 2_406_400)
        # Materialize even device-only outputs to check every LUT directly.
        os.environ["FLINT_DISABLE_RESIDENCY"] = "1"
        baseline = replay(lib, calls, params, expected, 0)
        assert (baseline.uploads, baseline.constants, baseline.downloads) == (
            18_124_800, 1_883_956 + 49 * 256, 13_969_200)
        del os.environ["FLINT_DISABLE_RESIDENCY"]
    os.environ["TEST_SEPARATE_BANKS"] = "1"
    split = replay(lib, calls, params, expected, 0)
    assert (split.uploads, split.downloads) == (12_032_000, 11_562_800)
    del os.environ["TEST_SEPARATE_BANKS"]
    check_incomplete_join(lib, calls, params, expected)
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
