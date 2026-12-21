"""Run the HLS entry point directly and through the board runner with fake XRT."""
import ctypes as ct
from itertools import product
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx

from scripts.npu import machine
from scripts.npu.isa import SRAM, Buffer, Command, Op, Program
from scripts.npu.lower import lower
from scripts.npu.reference import Reference
from scripts.npu.schedule import schedule

BUILD = Path("build/npu").resolve()


class Engine:
    def __init__(self, kib):
        self.capacity = kib * 1024
        lib = ct.CDLL(str(BUILD / f"engine{kib}.so"))
        self.words = (ct.c_uint64 * 4).in_dll(lib, "mac_words")
        self.kernel = lib.flint_npu
        self.kernel.argtypes = [ct.c_void_p] * 3 + [ct.c_uint32] * 2 + [ct.c_uint64]
        self.kernel.restype = None

    def launch(self, program, image, tag=0, patch=None, truncate=0):
        code = np.frombuffer(program.encode(), "<u4").copy()
        for index, value in (patch or {}).items():
            code[index] = value
        # Fresh poisoned DDR for each launch. Only the prefix in SRAM may persist.
        storage = np.full(program.ddr + 128, -31, np.int8)
        arena = storage[64:-64]
        arena[program.image.addr:program.image.end] = image.ravel()
        status = np.full(4, 0xffffffff, "<u4")
        self.words[:] = [0] * 4
        self.kernel(code.ctypes.data, arena.ctypes.data, status.ctypes.data,
                    code.nbytes - truncate, arena.nbytes, tag)
        np.testing.assert_array_equal(storage[:64], -31)
        np.testing.assert_array_equal(storage[-64:], -31)
        return tuple(map(int, status)), arena

    def check(self, program, image, heads, tag=0, warm=False):
        status, arena = self.launch(program, image, tag)
        filled = 0 if warm else program.resident
        np.testing.assert_equal(status, (0, len(program.commands), filled, self.capacity))
        counts = machine.measure(program)
        reads, weights, metadata, writes = (4 * n for n in self.words)
        np.testing.assert_equal((reads, weights + metadata, writes),
                                (counts["ddr_read"], counts["constants"] + filled, counts["ddr_write"]))
        for i, buf in enumerate(program.outputs):
            actual = arena[buf.addr:buf.end].reshape(buf.shape)
            np.testing.assert_array_equal(actual, heads[i], err_msg=f"head {i}")


class TestHardware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = onnx.load("models/yolov5n-int8.onnx")
        cls.graph = lower(model)
        cls.engines = {k: Engine(k) for k in (256, 512)}
        cls.normal = schedule(cls.graph, 256 * 1024, 64).program
        cls.pinned = schedule(cls.graph, 256 * 1024, 64, order="chain", pin=16384).program
        image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
        ref = Reference(model, cls.graph)
        cls.image, cls.heads, _ = ref.check(cls.normal.encode(), image)
        cls.other, cls.expected, _ = ref.check(cls.pinned.encode(), 1 - image)

    def test_schedules(self):
        # Optional full sweep across both firmware sizes, schedules and tile heights.
        plans = [(0, 0, "graph", True, "first"), (128, 7, "graph", False, "first"),
                 (256, 64, "graph", True, "first"), (512, 32, "chain", True, "reuse")]
        if os.environ.get("NPU_SWEEP") == "1":
            plans.extend(product((0, 64, 128, 256, 512), (0, 4, 8, 16, 32, 64),
                                 ("graph", "chain"), (True,), ("first", "reuse")))
        ops = set()
        for kib, rows, order, alias, policy in plans:
            with self.subTest(kib=kib, rows=rows, order=order, alias=alias, policy=policy):
                p = schedule(self.graph, kib * 1024, rows, order, alias, policy).program
                ops.update(c.op for c in p.commands)
                self.engines[max(kib, 256)].check(p, self.image, self.heads)
        self.assertEqual(ops, set(Op))

    def test_pin_lifetime(self):
        e, p = self.engines[256], self.pinned
        self.assertGreater(p.resident, 0)
        e.check(p, self.image, self.heads, tag=1)
        e.check(p, self.other, self.expected, tag=1, warm=True)
        e.check(p, self.image, self.heads, tag=(1 << 63) | 1)
        e.check(p, self.other, self.expected, tag=1, warm=True)
        e.check(p, self.image, self.heads, tag=2)
        e.check(self.normal, self.image, self.heads, tag=3)
        e.check(p, self.other, self.expected, tag=2)
        e.check(p, self.image, self.heads)
        e.check(p, self.other, self.expected)

    def test_validation(self):
        p = self.normal
        e = self.engines[256]
        code = 8 + 4 * (1 + len(p.outputs))
        conv = code + 16
        data = code + 16 * len(p.commands)
        none = 0xffffffff
        self.assertEqual([cmd.op for cmd in p.commands[:2]], [Op.LOAD, Op.CONV])
        for patch, error, pc in [
                ({0: 0}, 1, none), ({2: 512 * 1024}, 1, none), ({3: p.ddr + 4}, 1, none),
                ({5: 0xffffffff}, 1, none), ({8: SRAM}, 2, none), ({12: 0}, 2, none),
                ({code: 99}, 3, 0), ({code + 2: SRAM + p.sram}, 5, 0),
                ({code + 15: 0xfffffffc}, 5, 0), ({conv + 10: 4}, 4, 1),
                ({conv + 2: p.commands[1].a}, 7, 1), ({conv + 14: len(p.constants)}, 6, 1),
                ({data + 3: 2}, 6, 1), ({data + 4: 0}, 6, 1), ({7: 20}, 6, 1)]:
            with self.subTest(patch=patch):
                status, _ = e.launch(p, self.image, patch=patch)
                self.assertEqual(status[:2], (error, pc))
        for truncate in (4, len(p.encode()) - 8):
            status, _ = e.launch(p, self.image, truncate=truncate)
            self.assertEqual(status[:2], (1, none))

    def test_small_vectors(self):
        # Negative-only channels, short rows and the maximum line buffer width.
        e = self.engines[256]
        for h, w in [(1, 4), (3, 8), (7, 1024)]:
            n = 2 * h * w
            image = np.random.default_rng(w).integers(-128, 0, (2, h, w), dtype=np.int8)
            p = Program(n, 5 * n, Buffer(0, 2, h, w), (Buffer(n, 2, h * 2, w * 2),),
                        (Command(Op.MAXPOOL, 0, SRAM, 2, h, w),
                         Command(Op.RESIZE, SRAM, n, 2, h, w)), b"")
            e.check(p, image, machine.run(p.encode(), image))

    def test_all_lookup_codes(self):
        # Every calibrated residual sees every signed INT8 pair, including
        # rare codes that the two test images may never reach.
        values = np.arange(-128, 128, dtype=np.int8)
        image = np.stack(np.meshgrid(values, values))
        n = values.size ** 2
        seen = set()
        for cmd in self.normal.commands:
            if cmd.op not in (Op.MAP, Op.ADD) or cmd.params in seen:
                continue
            seen.add(cmd.params)
            size = cmd.constant_bytes(self.normal.constants)
            params = self.normal.constants[cmd.params:cmd.params + size]
            op = Command(cmd.op, 0, 2 * n, 1, 256, 256, b=n if cmd.op == Op.ADD else 0)
            p = Program(0, 3 * n, Buffer(0, 2, 256, 256), (op.output,), (op,), params)
            self.engines[256].check(p, image, machine.run(p.encode(), image))
        self.assertEqual(len(seen), 11)

    def test_failed_launch_invalidates_prefix(self):
        # A failed fill must never publish the new tag or leave a previous tag live.
        e = self.engines[256]
        image = np.arange(4, dtype=np.int8).reshape(1, 1, 4)
        p = Program(1032, 8, Buffer(0, 1, 1, 4), (Buffer(4, 1, 1, 4),),
                    (Command(Op.ADD, 0, 4, 1, 1, 4),), bytes(1032), 1032)
        result = (np.zeros_like(image),)
        e.check(p, image, result, tag=40)
        for index, bad in [(0, 1 << 24), (1, 24), (2, 1 << 31)]:
            status, _ = e.launch(p, image, tag=41, patch={32 + index: bad})
            self.assertEqual(status[:3], (6, 0, p.resident))
            e.check(p, image, result, tag=40)

    def test_runner(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            args = [BUILD / "runner", "mock.xclbin", "program.flint", "images.i8", "256", "2"]
            (folder / "images.i8").write_bytes(self.image.tobytes() + self.other.tobytes())
            (folder / "program.flint").write_bytes(self.pinned.encode())
            subprocess.run(args, cwd=d, check=True)
            self.assertEqual((folder / "heads.i8").read_bytes(),
                             b"".join(y.tobytes() for y in (*self.heads, *self.expected)))
            code = np.frombuffer(self.normal.encode(), "<u4").copy()
            # Skip the producer by reading a valid but unwritten DDR region.
            code[8 + 4 * (1 + len(self.normal.outputs)) + 1] = self.normal.image.end
            (folder / "program.flint").write_bytes(code.tobytes())
            failed = subprocess.run(args, cwd=d, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(b"read before write", failed.stderr)
