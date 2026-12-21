"""ISA, memory planner, native MAC and full quantized graph checks."""
import ctypes as ct
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from scripts.npu import machine
from scripts.npu.isa import ADD_PARAMS, COMMAND, CONV_PARAMS, SRAM, Buffer, Command, Op, Program
from scripts.npu.lower import encode_add, lower
from scripts.npu.reference import Reference
from scripts.npu.schedule import schedule


class NativeMAC:
    """Cross-check every convolution and its four port counts against MacInt8.cpp."""

    def __init__(self):
        lib = ct.CDLL("build/npu/mac.so")
        self.words = (ct.c_uint64 * 4).in_dll(lib, "mac_words")
        self.kernel = lib.mac_i8
        self.kernel.restype = None
        self.kernel.argtypes = ([ct.c_void_p] * 4 + [ct.c_int] * 14 + [ct.c_uint32] +
                                [ct.c_int] * 5 + [ct.c_uint32])
        self.python = machine.conv
        self.checked = 0

    def __call__(self, cmd, x, constants):
        expected = self.python(cmd, x, constants)
        actual = np.bitwise_not(expected)
        xz, wz, yz, silu, scale = CONV_PARAMS.unpack_from(constants, cmd.params)
        start = cmd.params + CONV_PARAMS.size
        w = np.frombuffer(constants, np.int8, cmd.weights, start)
        b = np.frombuffer(constants, "<i4", cmd.m + 64 * silu, start + cmd.weights)
        assert x.flags.c_contiguous and actual.flags.c_contiguous
        self.words[:] = [0] * 4
        # Use packed external ports for both simulator banks. This exercises
        # native MAC arithmetic and pass counts without any firmware extension.
        self.kernel(x.ctypes.data, w.ctypes.data, b.ctypes.data, actual.ctypes.data,
                    1, cmd.c, cmd.h, cmd.w, cmd.m, cmd.oh, cmd.ow, cmd.k, cmd.left,
                    cmd.top, cmd.stride, cmd.stride, xz, wz, np.float32(scale).view(np.uint32),
                    yz, -1, -1, 0, silu, 0)
        np.testing.assert_array_equal(actual, expected, err_msg=str(cmd))
        np.testing.assert_array_equal([n * 4 for n in self.words],
                                      [x.nbytes * cmd.passes, w.nbytes, b.nbytes, actual.nbytes],
                                      err_msg=str(cmd))
        self.checked += 1
        return actual


class TestMachine(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(16, dtype=np.int8).reshape(2, 2, 4)
        self.program = Program(8, 32, Buffer(0, 2, 2, 4), (Buffer(16, 2, 2, 4),),
                               tuple(cmd for i in (4, 0) for cmd in (
                                   Command(Op.LOAD, i, SRAM, 2, 1, 4, pitch=8),
                                   Command(Op.STORE, SRAM, 16 + i, 2, 1, 4, b=8))), b"")

    def test_strided_dma_and_binary(self):
        data = self.program.encode()
        self.assertEqual(COMMAND.size, 64)
        self.assertEqual(Program.decode(data), self.program)
        out, = machine.run(data, self.image)
        np.testing.assert_array_equal(out, self.image)
        for bad in (data[:3], data[:-1], data + b"!", b"BAD!" + data, data[:4] + b"\x02" + data[5:]):
            with self.assertRaises(ValueError):
                Program.decode(bad)

    def test_invalid_accesses(self):
        p = self.program
        for cmd in (replace(p.commands[0], dst=SRAM + 4), replace(p.commands[0], pitch=2),
                    replace(p.commands[0], op=Op.STORE), Command(Op.COPY, 0, 4, 2, 2, 4),
                    Command(Op.MAP, 0, 16, 2, 2, 4), Command(Op.ADD, 0, 16, 2, 2, 4)):
            with self.assertRaises(ValueError):
                replace(p, commands=(cmd,)).encode()
        for commands in (p.commands[1:], p.commands[:2]):
            with self.assertRaisesRegex(ValueError, "read before write"):
                machine.run(replace(p, commands=commands).encode(), self.image)

    def test_add_codes(self):
        x, y = np.meshgrid(np.arange(-128, 128, dtype=np.int8),
                           np.arange(-128, 128, dtype=np.int8), indexing="ij")
        expected = np.rint(x * .5 + y * .75).clip(-128, 127).astype(np.int8)
        # Half-even ties need not be representable by a fixed bias per column.
        with self.assertRaisesRegex(ValueError, "no exact"):
            encode_add(expected, .5)
        expected = (x.astype(np.int32) * 3 - y.astype(np.int32)).clip(-128, 127).astype(np.int8)
        data = encode_add(expected, 3)
        self.assertEqual(len(data), ADD_PARAMS.size)
        cmd = Command(Op.ADD, 0, 131072, 1, 256, 256, b=65536)
        np.testing.assert_array_equal(machine.compute(cmd, (x, y), data), expected)


class TestYOLO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = onnx.load("models/yolov5n-int8.onnx")
        cls.graph = lower(original)
        cls.ref = Reference(original, cls.graph)
        cls.image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)

    def test_native_tiled(self):
        plan = schedule(self.graph, 256 * 1024, 64)
        self.assertTrue(plan.tiled)
        native = NativeMAC()
        with patch.object(machine, "conv", native):
            self.ref.check(plan.program.encode(), self.image)
        self.assertEqual(native.checked, 60 + sum(2 * (tiles - 1) for _, tiles in plan.tiled))

    def test_placements(self):
        rng = np.random.default_rng(42)
        for kib, rows, order, alias, policy, image in [
                (0, 0, "graph", True, "first", "bus"),
                (64, 16, "chain", True, "reuse", "random"),
                (128, 7, "graph", False, "first", "random"),
                (256, 0, "graph", True, "first", "zeros"),
                (512, 32, "chain", True, "reuse", "random"),
                (4096, 0, "graph", True, "first", "bus")]:
            with self.subTest(kib=kib, rows=rows):
                plan = schedule(self.graph, kib * 1024, rows, order, alias, policy)
                data = plan.program.encode()
                self.assertEqual(Program.decode(data).encode(), data)
                x = {"bus": self.image, "random": rng.random(self.image.shape, dtype=np.float32),
                     "zeros": np.zeros_like(self.image)}[image]
                self.ref.check(data, x)
                counts = machine.measure(plan.program)
                self.assertEqual((counts["host_input"], counts["host_output"]), (1228800, 2142000))
                if kib == 4096:
                    self.assertEqual(counts["ddr_read"], counts["host_input"])
                    self.assertEqual(counts["ddr_write"], counts["host_output"])

    def test_traffic(self):
        def measure(kib, rows=0):
            return machine.measure(schedule(self.graph, kib * 1024, rows).program)
        ddr = measure(0)
        whole = measure(256)
        tiled = measure(256, 64)
        self.assertEqual(ddr["commands"], 60 + 7 + 4 + 3 + 2)
        self.assertEqual(ddr["macs"], 2_234_060_800)
        self.assertEqual(ddr["constants"], 1_896_500 + 60 * 20 + 7 * 1032 + 4 * 256)
        self.assertLess(whole["ddr_total"], ddr["ddr_total"])
        self.assertLess(tiled["ddr_total"], whole["ddr_total"])
        self.assertGreater(tiled["macs"], whole["macs"])
        self.assertGreater(tiled["constants"], whole["constants"])

    def test_resident_constants(self):
        plan = schedule(self.graph, 256 * 1024, 64, order="chain", pin=16 * 1024)
        p = plan.program
        self.assertTrue(0 < p.resident <= 16 * 1024)
        counts = machine.measure(p)
        self.assertEqual(counts["ddr_cold"] - counts["ddr_total"], p.resident)
        self.assertGreater(counts["pinned_read"], p.resident)
        self.ref.check(p.encode(), self.image)
        with self.assertRaisesRegex(ValueError, "residency boundary"):
            replace(p, resident=4).encode()


if __name__ == "__main__":
    unittest.main()
