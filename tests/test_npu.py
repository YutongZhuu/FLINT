"""ISA, memory planner, native MAC and full quantized graph checks."""
from dataclasses import replace
import hashlib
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

from native_engine import Engine, pack_fixture
from scripts.npu import machine
from scripts.npu.isa import ADD_PARAMS, COMMAND, CONV_PARAMS, SRAM, Buffer, Command, Op, Program
from scripts.npu.compiler import COMPILER, compile_graph, import_model
from scripts.npu.reference import Reference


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
        data = pack_fixture(self.program)
        self.assertEqual(COMMAND.size, 64)
        self.assertEqual(Program.decode(data), self.program)
        out, = machine.run(data, self.image)
        np.testing.assert_array_equal(out, self.image)
        for bad in (data[:3], data[:-1], data + b"!", b"BAD!" + data, data[:4] + b"\x02" + data[5:]):
            with self.assertRaises(ValueError):
                Program.decode(bad)

    def test_spills_in_reused_io(self):
        p = self.program
        # Read one input strip twice, then reuse both I/O ranges as scratch.
        cmds = (p.commands[0], *p.commands, Command(Op.COPY, 16, 0, 2, 2, 4),
                Command(Op.COPY, 0, 16, 2, 2, 4))
        program = replace(p, commands=cmds)
        out, = machine.run(pack_fixture(program), self.image)
        np.testing.assert_array_equal(out, self.image)
        counts = machine.measure(program)
        self.assertEqual((counts["ddr_read"], counts["ddr_write"]), (56, 48))
        self.assertEqual((counts["spill_read"], counts["spill_write"]), (32, 32))

    def test_activation_bursts(self):
        def reads(cmd):
            return machine.traffic(cmd, b"")["gmem1_reads"]

        # A page cut adds a request only if the split cannot fit in the
        # existing 64-word transfers. The second plane starts a new loop.
        copy = Command(Op.COPY, 0, 8192, 1, 1, 320)
        self.assertEqual(reads(copy), 2)
        self.assertEqual(reads(replace(copy, a=4096 - 128)), 2)
        self.assertEqual(reads(replace(copy, a=4096 - 32)), 3)
        self.assertEqual(reads(replace(copy, c=2, w=32, b=64)), 2)
        self.assertEqual(reads(replace(copy, op=Op.STORE, a=SRAM)), 0)
        self.assertEqual(machine.measure(self.program)["gmem1_reads"], 4)
        # Each successive channel starts four bytes earlier in its page.
        # The last three 16-byte rows cross a page boundary.
        tile = Command(Op.CONV, 0, 16384, 4, 1, 16, m=1, oh=1, ow=16,
                       k=3, stride=1, left=1, top=1, pitch=4092)
        params = CONV_PARAMS.pack(0, 0, 0, 0, 1) + bytes(tile.weights + 4)
        self.assertEqual(machine.traffic(tile, params)["gmem1_reads"], 7)

    def test_invalid_accesses(self):
        p = self.program
        for cmd in (replace(p.commands[0], dst=SRAM + 4), replace(p.commands[0], pitch=2),
                    replace(p.commands[0], op=Op.STORE), Command(Op.COPY, 0, 4, 2, 2, 4),
                    Command(Op.MAP, 0, 16, 2, 2, 4), Command(Op.ADD, 0, 16, 2, 2, 4)):
            with self.assertRaises(ValueError):
                replace(p, commands=(cmd,)).check()
        for commands in (p.commands[1:], p.commands[:2]):
            with self.assertRaisesRegex(ValueError, "read before write"):
                machine.run(pack_fixture(replace(p, commands=commands)), self.image)

    def test_device_limits(self):
        p = self.program
        outputs = tuple(Buffer(16 + 4 * i, 1, 1, 4) for i in range(17))
        replace(p, ddr=128, outputs=outputs[:16]).check()
        for bad in (replace(p, sram=9), replace(p, ddr=33), replace(p, constants=b"x"),
                    replace(p, ddr=128, outputs=outputs)):
            with self.assertRaisesRegex(ValueError, "program dimensions"):
                bad.check()

        dst = 1 << 19
        params = CONV_PARAMS.pack(0, 0, 0, 0, 1) + bytes(1200)
        point = Command(Op.CONV, 0, dst, 4, 1, 4, m=4, oh=1, ow=4, k=1, stride=1)
        spatial = replace(point, c=128, h=3, w=80, m=1, ow=80, k=3, left=1)
        stem = replace(point, h=6, w=680, m=1, ow=340, k=6, left=2, stride=2)
        for valid in (point, spatial, stem):
            valid.check(0, 2 * dst, params)
        for cmd in (replace(point, c=1), replace(point, w=32768, ow=32768),
                    replace(spatial, w=84, ow=84), replace(stem, w=688, ow=344),
                    Command(Op.MAXPOOL, 0, dst, 1, 2, 6), Command(Op.RESIZE, 0, dst, 1, 1, 1028),
                    Command(Op.COPY, 0, dst, 65536, 1, 4),
                    Command(Op.COPY, 0, dst, 2, 1, 3, pitch=4, b=4)):
            with self.subTest(cmd=cmd), self.assertRaises(ValueError):
                cmd.check(0, 2 * dst, params)

    def test_sram_fragmentation(self):
        # The second 200-byte tensor stays live across an 800-byte resize.
        # Against the high edge they fit in 1 KiB. With 2 KiB first fit ties.
        small, large = "tensor<1x10x20xi8>", "tensor<1x20x40xi8>"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fork.mlir"
            path.write_text(f"""
module {{
  %0 = "flint.input"() <{{tensor = "x"}}> : () -> {small}
  %1 = "flint.maxpool"(%0) <{{tensor = "a"}}> : ({small}) -> {small}
  %2 = "flint.maxpool"(%1) <{{tensor = "b"}}> : ({small}) -> {small}
  %3 = "flint.resize"(%2) <{{tensor = "c"}}> : ({small}) -> {large}
  %4 = "flint.maxpool"(%2) <{{tensor = "d"}}> : ({small}) -> {small}
  %5 = "flint.maxpool"(%3) <{{tensor = "e"}}> : ({large}) -> {large}
  "flint.output"(%4, %5) : ({small}, {large}) -> ()
}}
""")
            for kib, offset in [(1, 824), (2, 200)]:
                subprocess.check_output([COMPILER, path, "--kib", str(kib), "--out", folder])
                program = Program.decode((path.parent / "program.flint").read_bytes())
                self.assertEqual(program.commands[1].dst, SRAM + offset)
                stats = machine.measure(program)
                self.assertEqual(stats["spill_read"] + stats["spill_write"], 0)

    def test_identity_chain(self):
        # Keep the input and output distinct. Two middle identities may share
        # storage even when an earlier value feeds another branch.
        values = np.arange(-128, 128, dtype=np.int8)
        mapped = values.copy()
        mapped[-1] = -128
        t = "tensor<1x8x32xi8>"
        ops = [f'%0 = "flint.input"() <{{tensor = "x"}}> : () -> {t}']
        for i, (src, table) in enumerate([(i, values) for i in range(4)] + [(1, mapped)], 1):
            ops.append(f'%{i} = "flint.map"(%{src}) <{{tensor = "v{i}", table = '
                       f'dense<"0x{table.tobytes().hex()}"> : tensor<256xi8>}}> : ({t}) -> {t}')
        ops.append(f'"flint.output"(%4, %5) : ({t}, {t}) -> ()')
        with TemporaryDirectory() as folder:
            path = Path(folder) / "identity.mlir"
            path.write_text("module {\n" + "\n".join(ops) + "\n}")
            image = values.reshape(1, 8, 32)
            for options, count in [([], 3), (["--copy"], 5)]:
                subprocess.check_output([COMPILER, path, "--kib", "0", "--out", folder, *options])
                data = (path.parent / "program.flint").read_bytes()
                program = Program.decode(data)
                self.assertEqual(len(program.commands), count)
                self.assertEqual(program.constants, mapped.tobytes())
                out = machine.run(data, image)
                np.testing.assert_array_equal(np.array(out).reshape(2, 256), [values, mapped])
                Engine(256).check(program, image, out)

    def test_exact_conv_before_bias(self):
        # Cancel an odd dot product on either side of the FP32 integer limit.
        # Rounding before the bias changes the final answer by one.
        cmd = Command(Op.CONV, 0, 2048, 512, 1, 4, m=1, oh=1, ow=4, k=1, stride=1)
        x = np.full((512, 1, 4), 127, np.int8)
        for count in (257, 259):
            weights = np.full(512, -128, np.int8)
            weights[:count] = 127
            bias = np.array([1 - count * 255 * 255], "<i4")
            params = CONV_PARAMS.pack(-128, -128, 0, 0, 1.) + weights.tobytes() + bias.tobytes()
            expected = np.ones((1, 1, 4), np.int8)
            np.testing.assert_array_equal(machine.conv(cmd, x, params), expected)
            Engine(256).check_conv(cmd, x, params, expected)

    def test_add_codes(self):
        x, y = np.meshgrid(np.arange(-128, 128, dtype=np.int8),
                           np.arange(-128, 128, dtype=np.int8), indexing="ij")
        expected = np.rint(x * .5 + y * .75).clip(-128, 127).astype(np.int8)
        def compile_add(table, ratio):
            with TemporaryDirectory() as folder:
                path = Path(folder) / "add.mlir"
                path.write_text(f"""
module {{
  %0 = "flint.input"() <{{tensor = "x"}}> : () -> tensor<1x256x256xi8>
  %1 = "flint.add"(%0, %0) <{{tensor = "y", ratio = {ratio:.1f} : f64,
    table = dense<"0x{table.tobytes().hex()}"> : tensor<256x256xi8>}}>
    : (tensor<1x256x256xi8>, tensor<1x256x256xi8>) -> tensor<1x256x256xi8>
  "flint.output"(%1) : (tensor<1x256x256xi8>) -> ()
}}
""")
                result = subprocess.run([COMPILER, path, "--out", folder], capture_output=True, text=True)
                if result.returncode:
                    raise ValueError(result.stderr)
                return Program.decode((path.parent / "program.flint").read_bytes()).constants

        # Half-even ties need not be representable by a fixed bias per column.
        with self.assertRaisesRegex(ValueError, "no exact"):
            compile_add(expected, .5)
        expected = (x.astype(np.int32) * 3 - y.astype(np.int32)).clip(-128, 127).astype(np.int8)
        data = compile_add(expected, 3)
        self.assertEqual(len(data), ADD_PARAMS.size)
        cmd = Command(Op.ADD, 0, 131072, 1, 256, 256, b=65536)
        np.testing.assert_array_equal(machine.compute(cmd, (x, y), data), expected)


class TestYOLO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = onnx.load("models/yolov5n-int8.onnx")
        cls.graph = import_model(original)
        cls.ref = Reference(original, cls.graph)
        cls.image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)

    def test_mlir_round_trip(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            plan = compile_graph(self.graph, 256, 64, emit_dir=out)
            logical = (out / "flint.mlir").read_text()
            self.assertEqual(logical.count('"flint.conv_i8"'), 60)
            self.assertEqual(logical.count("silu = dense<"), 49)
            self.assertEqual(logical.count('"flint.silu"'), 2)
            self.assertEqual(logical.count('"flint.concat"'), 13)
            self.assertEqual(logical.count('"flint.add"'), 7)
            self.assertNotIn("flint_isa.", logical)
            physical = (out / "flint_isa.mlir").read_text()
            self.assertNotIn('"flint.', physical)
            self.assertEqual(physical.count('"flint_isa.'), 1 + len(plan.program.commands))
            for name in ("flint.mlir", "flint_isa.mlir"):
                subprocess.check_output([COMPILER, out / name, "--rows", "64", "--out", out])
                self.assertEqual((out / "program.flint").read_bytes(), plan.data)
            # Changing the physical source address must be caught by the assembler.
            bad = out / "invalid.mlir"
            bad.write_text(physical.replace("src = 0 : i64", "src = 1 : i64", 1))
            result = subprocess.run([COMPILER, bad, "--out", out], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid instruction", result.stderr)
            self.assertEqual((out / "program.flint").read_bytes(), plan.data)

    def test_mlir_rejects_invalid_graph(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.mlir"
            path.write_text("""
module {
  %0 = "flint.input"() <{tensor = "x"}> : () -> tensor<4x8x8xi8>
  %1 = "flint.resize"(%0) <{tensor = "y"}> : (tensor<4x8x8xi8>) -> tensor<4x8x16xi8>
  "flint.output"(%1) : (tensor<4x8x16xi8>) -> ()
}
""")
            result = subprocess.run([COMPILER, path, "--out", folder], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected nearest 2x", result.stderr)
            self.assertFalse((path.parent / "program.flint").exists())

    def test_kernel_exceeds_padded_input(self):
        # (-1) / 2 truncates to zero in C++. There is no complete window.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "short.mlir"
            path.write_text("""
module {
  %0 = "flint.input"() <{tensor = "x"}> : () -> tensor<4x2x8xi8>
  %1 = "flint.conv_i8"(%0) <{tensor = "y", weights = dense<1> : tensor<4x4x3x3xi8>,
    bias = dense<0> : tensor<4xi32>, pads = array<i64: 0,1,0,1>, stride = 2 : i64,
    xZero = 0 : i64, wZero = 0 : i64, yZero = 0 : i64, scale = 1.0 : f32}>
    : (tensor<4x2x8xi8>) -> tensor<4x1x4xi8>
  "flint.output"(%1) : (tensor<4x1x4xi8>) -> ()
}
""")
            result = subprocess.run([COMPILER, path, "--out", folder], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid convolution geometry", result.stderr)
            self.assertFalse((path.parent / "program.flint").exists())

    def test_initializer_metadata(self):
        model = onnx.load("models/yolov5n-int8.onnx")
        weight = next(t for t in model.graph.initializer if t.data_type == onnx.TensorProto.INT8
                      and len(t.dims) == 4 and t.dims[0] > 1)
        model.graph.value_info.append(onnx.helper.make_tensor_value_info(weight.name, weight.data_type, weight.dims))
        self.assertEqual(compile_graph(import_model(model), 256).data, compile_graph(self.graph, 256).data)

    def test_reserved_domain(self):
        original = onnx.load("models/yolov5n-int8.onnx")
        for name in ("flint", "flint_isa"):
            original.opset_import.add(domain=name, version=1)
            with self.assertRaisesRegex(ValueError, "reserved compiler domain"):
                import_model(original)
            del original.opset_import[-1]

    def test_program_digests(self):
        # FLNT v1 programs for the checked-in model, including DDR placement.
        for options, digest in [
                ((256, 64), "f497e31030e384f8d70570783bebbe11c0e073410fee548f189a1f3d2a5bde87"),
                ((256, 64, "chain", True, "first", 16),
                 "b01a73957f5a08933f944084515c5152ff82498dbfb09010e4b1fad2fe25d96e"),
                ((128, 8, "graph", False, "reuse"),
                 "c4ee8d3b12cd48b6d8459bba3320559c1630b28e8d6e8c67171e7e262434502b")]:
            with self.subTest(options=options):
                data = compile_graph(self.graph, *options).data
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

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
            self.assertEqual(int(records["FLINT_TRAFFIC"]["gmem1_reads"]), stats["gmem1_reads"])
            self.assertEqual(sum(map(int, records["FLINT_DDR"].values())), stats["ddr_total"])
            self.assertEqual(float(records["FLINT_COMPUTE"]["useful_mac_per_byte"]), stats["useful_mac_per_byte"])
            # Disassembly is a data stream and must remain free of log records.
            listing = subprocess.check_output([*cli, "disasm", out / "program.flint"], text=True)
            self.assertEqual(len(listing.splitlines()), stats["commands"])
            self.assertTrue(listing.startswith("0000 CONV"))
            self.assertEqual(records["FLINT_PLAN"]["rows"], "0")
            self.assertEqual(stats["pairs"], 0)
            self.assertEqual(stats["commands"], 76)
            subprocess.check_output([COMPILER, "models/yolov5n-int8.onnx", "--out", out / "native"])
            self.assertEqual((out / "native/program.flint").read_bytes(), (out / "program.flint").read_bytes())

    def test_native_tiled(self):
        plan = compile_graph(self.graph, 256, 64)
        self.assertTrue(plan.tiled)
        transfers = [(c.op, c.c, c.h, c.w, c.pitch, c.b) for c in plan.program.commands
                     if c.op in (Op.LOAD, Op.STORE, Op.COPY)]
        self.assertEqual(transfers, [(Op.STORE, 128, 40, 40, 0, 0)])  # Identity calibration only.
        self.assertEqual(len(plan.program.commands), 106)
        native = NativeMAC()
        with patch.object(machine, "conv", native):
            self.ref.check(plan.data, self.image)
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
                plan = compile_graph(self.graph, kib, rows, order, alias, policy)
                data = plan.data
                self.assertEqual(pack_fixture(Program.decode(data)), data)
                x = {"bus": self.image, "random": rng.random(self.image.shape, dtype=np.float32),
                     "zeros": np.zeros_like(self.image)}[image]
                self.ref.check(data, x)
                counts = machine.measure(plan.program)
                self.assertEqual((counts["host_input"], counts["host_output"]), (1228800, 2142000))
                self.assertEqual(plan.program.ddr, counts["host_input"] + counts["host_output"])
                if kib == 4096:
                    self.assertEqual(counts["ddr_read"], counts["host_input"])
                    self.assertEqual(counts["ddr_write"], counts["host_output"])

    def test_traffic(self):
        def measure(kib, rows=0):
            return machine.measure(compile_graph(self.graph, kib, rows).program)
        ddr = measure(0)
        whole = measure(256)
        tiled = measure(256, 64)
        self.assertEqual(ddr["commands"], 60 + 7 + 3 + 3 + 2)
        self.assertEqual(ddr["macs"], 2_234_060_800)
        self.assertEqual(ddr["constants"], 1_896_500 + 60 * 20 + 7 * 1032 + 3 * 256)
        self.assertLess(whole["ddr_total"], ddr["ddr_total"])
        self.assertLess(tiled["ddr_total"], whole["ddr_total"])
        self.assertGreater(tiled["macs"], whole["macs"])
        self.assertGreater(tiled["constants"], whole["constants"])
        self.assertEqual((whole["gmem1_reads"], tiled["gmem1_reads"]), (153856, 132738))

    def test_window_reuse(self):
        plan = compile_graph(self.graph, 256, order="chain", policy="reuse")
        self.ref.check(plan.data, self.image)
        commands = plan.program.commands
        pools = [c for c in commands if c.op == Op.MAXPOOL]
        self.assertEqual(len(pools), 3)
        self.assertTrue(all(c.a & c.dst & SRAM for c in pools))
        repeated = [c for c in commands if c.passes == 4]
        self.assertEqual(len(repeated), 1)
        self.assertTrue(repeated[0].a & SRAM)
        base = compile_graph(self.graph, 256).program
        self.assertEqual(len(commands), len(base.commands))
        stats = machine.measure(plan.program)
        self.assertLess(stats["ddr_total"], machine.measure(base)["ddr_total"])
        self.assertEqual(stats["gmem1_reads"], 100248)
        # Two-row tiles at the small fork would issue more DDR reads.
        tiled = compile_graph(self.graph, 256, 64, "chain", True, "reuse")
        self.assertEqual([n for _, n in tiled.tiled], [7, 3, 4])

    def test_resident_constants(self):
        plan = compile_graph(self.graph, 256, 64, order="chain", pin=16)
        p = plan.program
        self.assertTrue(0 < p.resident <= 16 * 1024)
        counts = machine.measure(p)
        self.assertEqual(counts["ddr_cold"] - counts["ddr_total"], p.resident)
        self.assertGreater(counts["pinned_read"], p.resident)
        self.ref.check(plan.data, self.image)
        with self.assertRaisesRegex(ValueError, "residency boundary"):
            replace(p, resident=4).check()


if __name__ == "__main__":
    unittest.main()
