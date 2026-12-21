"""ISA, memory planner, native MAC and full quantized graph checks."""
from dataclasses import replace
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx

from native_engine import Engine
from scripts.npu import machine
from scripts.npu.isa import ADD_PARAMS, COMMAND, SRAM, Buffer, Command, Op, Program
from scripts.npu.lower import encode_add, lower
from scripts.npu.qdq import is_flint_conv, lower_mac_graph
from scripts.npu.reference import Reference
from scripts.npu.schedule import schedule


class NativeMAC:
    """Cross-check each tiled convolution through a one-command FLNT program."""

    def __init__(self):
        self.engine = Engine(256)
        self.python = machine.conv
        self.checked = 0

    def __call__(self, cmd, x, constants):
        expected = self.python(cmd, x, constants)
        params = constants[cmd.params:cmd.params + cmd.constant_bytes(constants)]
        self.engine.check_conv(cmd, x, params, expected)
        self.checked += 1
        return expected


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

    def test_flint_dialect(self):
        original = onnx.load("models/yolov5n-int8.onnx")
        model, layers, _, _ = lower_mac_graph(original)
        onnx.checker.check_model(model)
        self.assertFalse(any(s.domain == "flint" for s in original.opset_import))
        self.assertEqual([s.version for s in model.opset_import if s.domain == "flint"], [1])
        calls = [n for n in model.graph.node if n.domain]
        self.assertEqual([(n.domain, n.op_type) for n in calls], [("flint", "conv_i8")] * 60)
        self.assertEqual([n.output[0] for n in calls], [layer.result for layer in layers])
        with self.assertRaisesRegex(ValueError, "reserved compiler domain"):
            lower_mac_graph(model)

    def test_conv_requires_full_name(self):
        for domain, op in [("other", "conv_i8"), ("flint", "other")]:
            self.assertFalse(is_flint_conv(onnx.helper.make_node(op, ["x"], ["y"], domain=domain)))

    def test_compiler_output(self):
        cli = [sys.executable, "-m", "scripts.npu"]
        with TemporaryDirectory(prefix="flint results ") as folder:
            out = Path(folder)
            result = subprocess.run([*cli, "compile", "--out", out], capture_output=True, text=True, check=True)
            records = {}
            for line in result.stdout.splitlines():
                tag, *fields = shlex.split(line)
                self.assertTrue(tag.startswith("FLINT_"))
                records[tag] = dict(field.split("=", 1) for field in fields)
            stats = json.loads((out / "plan.json").read_text())["summary"]
            self.assertEqual(records["FLINT_OUTPUT"], {"stage": "compile", "path": folder})
            self.assertEqual(int(records["FLINT_PLAN"]["commands"]), stats["commands"])
            self.assertEqual(int(records["FLINT_TRAFFIC"]["ddr_bytes"]), stats["ddr_total"])
            self.assertEqual(sum(map(int, records["FLINT_DDR"].values())), stats["ddr_total"])
            self.assertEqual(float(records["FLINT_COMPUTE"]["useful_mac_per_byte"]), stats["useful_mac_per_byte"])
            # Disassembly is a data stream and must remain free of log records.
            listing = subprocess.check_output([*cli, "disasm", out / "program.flint"], text=True)
            self.assertEqual(len(listing.splitlines()), stats["commands"])
            self.assertTrue(listing.startswith("0000 LOAD"))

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
