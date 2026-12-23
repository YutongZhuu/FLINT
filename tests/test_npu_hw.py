"""Run the HLS entry point directly and through the board runner with fake XRT."""
from dataclasses import replace
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import onnx
from PIL import Image

from native_engine import BUILD, Engine, pack_fixture
from scripts.npu import host, machine
from scripts.npu.isa import CONV_PARAMS, SRAM, Buffer, Command, Op, Program
from scripts.npu.compiler import compile_graph, import_model
from scripts.npu.pipeline import layer_work, work
from scripts.npu.reference import Reference
from scripts.yolo.postprocess_yolo import detections, report
from scripts.yolo.preprocess_yolo import geometry, letterbox


class TestHardware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = onnx.load("models/yolov5n-int8.onnx")
        cls.model = model
        cls.graph = import_model(model)
        cls.engines = {k: Engine(k) for k in (256, 512)}
        cls.widths = {8: Engine(256, 8), 16: cls.engines[256], 32: Engine(256, 32)}
        normal = compile_graph(cls.graph, 256, 64)
        pinned = compile_graph(cls.graph, 256, 64, order="chain", pin=16)
        cls.normal, cls.normal_bytes = normal.program, normal.data
        cls.normal_macs = normal.useful_macs
        cls.pinned, cls.pinned_bytes = pinned.program, pinned.data
        image = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
        cls.source = image
        ref = Reference(model, cls.graph)
        cls.image, cls.heads, cls.decoded = ref.check(cls.normal_bytes, image)
        cls.other, cls.expected, _ = ref.check(cls.pinned_bytes, 1 - image)

    def test_schedules(self):
        # Optional full sweep across both firmware sizes, schedules and tile heights.
        plans = [(0, 0, "graph", True, "first"), (128, 7, "graph", False, "first"),
                 (256, 64, "graph", True, "first"), (512, 32, "chain", True, "reuse")]
        if os.environ.get("SWEEP") == "1":
            plans.extend(product((0, 64, 128, 256, 512), (0, 4, 8, 16, 32, 64),
                                 ("graph", "chain"), (True,), ("first", "reuse")))
        ops = set()
        for kib, rows, order, alias, policy in plans:
            with self.subTest(kib=kib, rows=rows, order=order, alias=alias, policy=policy):
                plan = compile_graph(self.graph, kib, rows, order, alias, policy)
                ops.update(c.op for c in plan.program.commands)
                self.engines[max(kib, 256)].check(plan.program, self.image, self.heads, binary=plan.data)
        self.assertEqual(ops, set(Op))

    def test_tile_masks(self):
        untiled = compile_graph(self.graph, 256)
        for rows in (64, 8):
            baseline = compile_graph(self.graph, 256, rows)
            self.assertEqual(len(baseline.tiled), 4)
            for mask in range(16):
                with self.subTest(rows=rows, mask=mask):
                    plan = compile_graph(self.graph, 256, rows, tile_mask=mask)
                    self.assertEqual(plan.tiled, [p for i, p in enumerate(baseline.tiled) if mask & (1 << i)])
                    if mask in (0, 15):
                        self.assertEqual(plan.data, baseline.data if mask else untiled.data)
                    if mask in (5, 10) or os.environ.get("SWEEP") == "1":
                        self.engines[256].check(plan.program, self.image, self.heads, binary=plan.data)
        for rows, mask in ((64, 16), (0, 1)):
            with self.assertRaisesRegex(ValueError, "unavailable pair"):
                compile_graph(self.graph, 256, rows, tile_mask=mask)

    def test_mac_width(self):
        # Count useful issue slots separately from feedback bubbles and stalls.
        for rows, stripes in ((0, 7374), (32, 7496), (64, 7491)):
            plan = compile_graph(self.graph, 256, rows)
            program = plan.program
            convs = [cmd for cmd in program.commands if cmd.op == Op.CONV]
            narrow = self.widths[8]
            for channels, engine in self.widths.items():
                with self.subTest(rows=rows, channels=channels):
                    engine.check(program, self.image, self.heads, binary=plan.data)
                    expected = sum(((cmd.m + channels - 1) // channels) * (cmd.oh * cmd.ow // 4)
                                   * (cmd.c * cmd.k * cmd.k // 4) for cmd in convs)
                    model = work(convs, channels)
                    layers = layer_work(plan, channels)
                    self.assertEqual(len(layers), 60)
                    self.assertEqual(sum(layer["floor"] for layer in layers.values()), model["floor"])
                    self.assertEqual(model["issues"], expected)
                    self.assertEqual(model["stripes"], engine.stripes.value)
                    self.assertEqual(model["bubbles"], engine.bubbles.value)
                    self.assertEqual(engine.stages[:2], [model["loads"], model["windows"]])
                    self.assertEqual(model["macs"], machine.measure(program)["macs"])
                    self.assertEqual(engine.iterations.value, expected)
                    self.assertEqual(engine.stripes.value, stripes)
                    self.assertEqual(engine.bubbles.value, 0)
                    outputs = sum(cmd.output.size // 4 for cmd in convs)
                    local = sum(cmd.output.size // 4 for cmd in convs if cmd.dst & SRAM)
                    self.assertEqual(engine.stages[2:], [outputs, outputs - local, local])
                    self.assertEqual(engine.stages[2:], [model["stores"], model["ddr_commits"],
                                                         model["sram_commits"]])
                    self.assertEqual(engine.batches.value, model["batches"])
                    self.assertEqual(engine.point_reads.value, model["point_reads"])
                    self.assertEqual(engine.stages[:], narrow.stages[:])
                    self.assertEqual(engine.words[:], narrow.words[:])
                    self.assertEqual(engine.beats[:], narrow.beats[:])
                    if rows == 0:
                        self.assertEqual(engine.stages[:2], [4761600, 3027200])
                        self.assertEqual(engine.point_reads.value, 56608)
            self.assertEqual(self.widths[16].iterations.value * 2, narrow.iterations.value)

    def test_pipeline_model(self):
        # Four words per channel. The first final sums arrive with the
        # last input channel, then each group is received and requantized.
        point = Command(Op.CONV, 0, 1024, 64, 1, 16, m=16, oh=1, ow=16, k=1, stride=1)
        drain = replace(point, c=4, m=33)
        counts = work([point, drain], 16)
        self.assertEqual(counts["floor"], (63 + 1 + 16 + 16) * 4 + (3 + 3 + 33 + 33) * 4)
        self.assertEqual(counts["stripes"], 2)
        # One DDR run per channel covers four stripes. Only the last
        # three need to be replayed from the line banks.
        wide = replace(point, c=16, w=256, ow=256, dst=4096)
        counts = work([wide], 16)
        self.assertEqual(counts["point_reads"], 16)
        self.assertEqual(counts["prepare"], 64 * 16 + 3 * 16 * 4)
        # Draining four stripes starts at channel 15 of the first run.
        self.assertEqual(counts["floor"], 15 * 64 + 64 * (17 + 16))
        local = work([replace(wide, a=SRAM)], 16)
        self.assertEqual(local["prepare"], 64 * 16)
        self.assertEqual(local["floor"], 15 * 16 + 64 * (17 + 16))
        spatial = replace(point, c=16, k=3, left=1, top=1)
        counts = work([spatial], 16)
        # Row fill, 35 reductions before the final one, drain and commit.
        self.assertEqual(counts["floor"], (16 + 35 + 17 + 16) * 4)
        self.assertEqual(counts["issues"], 4 * 9 * 4)

        # The first batch is drain-limited. The last word reuses the same
        # input row and needs four issue slots per tap for MAC feedback.
        tail = replace(spatial, c=4, w=260, ow=260, dst=1040)
        for dst in (tail.dst, SRAM):
            counts = work([replace(tail, dst=dst)], 16)
            self.assertEqual(counts["batches"], 2)
            self.assertEqual(counts["loads"], 260)
            # Each batch needs eight reductions before it can drain.
            self.assertEqual(counts["floor"], 260 + 8 * (16 + 4) + 65 * (17 + 16))

    def test_output_batches(self):
        # Fill every staging pitch, then force a one-word tail. Check the
        # rolling rows across batches, a second filter block, and pinned data.
        rng = np.random.default_rng(207)
        for k, stride, c, h, w, m, pad in ((1, 1, 8, 1, 68, 257, 0),
                                           (1, 1, 128, 1, 500, 64, 0),
                                           (1, 1, 256, 1, 388, 64, 0),
                                           (1, 1, 512, 1, 124, 255, 0),
                                           (3, 1, 4, 3, 68, 257, 1),
                                           (3, 1, 4, 3, 132, 128, 1),
                                           (3, 1, 4, 3, 260, 64, 1),
                                           (6, 2, 3, 8, 520, 16, 2)):
            oh = (h + 2 * pad - k) // stride + 1
            ow = (w + 2 * pad - k) // stride + 1
            image = rng.integers(-128, 128, (c, h, w), dtype=np.int8)
            conv = Command(Op.CONV, 12, image.nbytes + 20, c, h, w, m=m, oh=oh, ow=ow,
                           k=k, left=pad, top=pad, stride=stride)
            params = CONV_PARAMS.pack(3, -7, 2, 0, 2 ** -12) + rng.bytes(conv.weights) + bytes(4 * m)
            expected = machine.conv(conv, image, params)
            words = expected.nbytes // 4
            for src, dst in product((0, SRAM), repeat=2):
                op = replace(conv, a=src + conv.a, dst=dst + conv.dst)
                commands = []
                if src:
                    commands.append(Command(Op.LOAD, conv.a, op.a, c, h, w))
                commands.append(op)
                if dst:
                    commands.append(Command(Op.STORE, op.dst, conv.dst, m, oh, ow))
                p = Program(256 * 1024, conv.output.end, conv.inputs[0], (conv.output,),
                            tuple(commands), params, resident=len(params))
                for channels, engine in self.widths.items():
                    with self.subTest(k=k, m=m, src=src, dst=dst, channels=channels):
                        engine.check(p, image, [expected])
                        self.assertEqual(engine.batches.value, (3 if m == 257 else 2) * oh)
                        self.assertEqual(engine.stages[0], image.nbytes * conv.passes // 4)
                        self.assertEqual(engine.stages[2:], [words, 0, words] if dst else [words, words, 0])
                        counts = work([op], channels)
                        self.assertEqual(engine.batches.value, counts["batches"])
                        self.assertEqual(engine.point_reads.value, counts["point_reads"])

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

    def test_program_read_volume(self):
        # Count 256-bit loads at the program interface. AXI burst formation
        # and the number of physical transactions require board counters.
        e = self.engines[256]
        for rows in (0, 32, 64):
            with self.subTest(rows=rows):
                plan = compile_graph(self.graph, 256, rows)
                p = plan.program
                e.check(p, self.image, self.heads, binary=plan.data)
                logical = len(plan.data) - len(p.constants) + machine.measure(p)["constants"]
                loaded = e.beats[0] * 32
                self.assertGreaterEqual(loaded, logical)
                self.assertLess(loaded, logical * 1.05)

    def test_unaligned_parameters(self):
        # Two outputs put commands halfway through a beat. Slide a partial
        # filter group and its biases through all eight starting lanes.
        e = self.engines[256]
        rng = np.random.default_rng(321)
        image = rng.integers(-128, 128, (4, 3, 4), dtype=np.int8)
        conv = Command(Op.CONV, 0, image.nbytes, 4, 3, 4, m=9, oh=3, ow=4,
                       k=3, stride=1, left=1, top=1)
        copy = Command(Op.COPY, 0, conv.output.end, 1, 1, 4)
        params = (CONV_PARAMS.pack(0, 0, 0, 0, 2 ** -11) + rng.bytes(conv.weights) +
                  np.arange(conv.m, dtype="<i4").tobytes())
        for lane in range(8):
            with self.subTest(lane=lane):
                constants = bytes(lane * 4) + params
                op = replace(conv, params=lane * 4)
                p = Program(0, copy.output.end, Buffer(0, *image.shape),
                            (op.output, copy.output), (op, copy), constants)
                expected = machine.run(pack_fixture(p), image)
                e.check(p, image, expected)
                pinned = replace(p, sram=len(constants), resident=len(constants))
                e.check(pinned, image, expected, tag=100 + lane)
                cold = e.beats[0]
                e.check(pinned, image, expected, tag=100 + lane, warm=True)
                self.assertEqual(e.beats[0], 1 + 3 + 2 * 3)  # header, I/O and two commands
                self.assertEqual(cold - e.beats[0], (4 + len(constants) // 4 + 7) // 8)
                # Removing a bias must fail validation even if it would still
                # fit inside the padded final beat.
                status, _ = e.launch(p, image, patch={6: len(constants) - 4}, truncate=4)
                self.assertEqual(status[:2], (6, 0))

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
        for truncate in (4, len(self.normal_bytes) - 8):
            status, _ = e.launch(p, self.image, truncate=truncate)
            self.assertEqual(status[:2], (1, none))

    def test_conv_tails(self):
        # Partial output groups, multi-pass filters and nontrivial zero points.
        rng = np.random.default_rng(2026)
        for k, stride, shape, m, pad in [(1, 1, (512, 4, 7), 257, 0),
                                         (1, 1, (12, 4, 5), 8, 0),
                                         (1, 1, (8, 1, 4), 1, 0),
                                         (1, 1, (8, 4, 17), 33, 0),
                                         (1, 1, (512, 4, 17), 129, 0),
                                         (1, 1, (12, 4, 17), 9, 0),
                                         (3, 1, (112, 5, 36), 127, 1),
                                         (3, 2, (128, 9, 16), 67, 1),
                                         (6, 1, (4, 8, 12), 13, 2),
                                         (6, 2, (3, 8, 16), 17, 2)]:
            c, h, w = shape
            oh = (h + 2 * pad - k) // stride + 1
            ow = (w + 2 * pad - k) // stride + 1
            # Stride-one 6x6 needs asymmetric padding for a packed width.
            if k == 6 and stride == 1:
                oh, ow = h, w
            x = rng.integers(-128, 128, shape, dtype=np.int8)
            cmd = Command(Op.CONV, 0, x.nbytes, c, h, w, m=m, oh=oh, ow=ow,
                          k=k, left=pad, top=pad, stride=stride)
            bias = rng.integers(-10000, 10000, m, dtype="<i4")
            if m > 1:
                bias[:2] = [-2147483648, 2147483647]
            params = (CONV_PARAMS.pack(-73, 41, -17, 1, 2 ** -14) +
                      rng.bytes(cmd.weights) + bias.tobytes() + rng.bytes(256))
            expected = machine.conv(cmd, x, params)
            for channels, engine in self.widths.items():
                with self.subTest(k=k, shape=shape, m=m, channels=channels):
                    engine.check_conv(cmd, x, params, expected)
                    model = work([cmd], channels)
                    self.assertEqual(engine.stripes.value, model["stripes"])
                    self.assertEqual(engine.bubbles.value, model["bubbles"])
                    if m == 1:
                        self.assertEqual(engine.iterations.value, 2)
                        self.assertEqual(engine.bubbles.value, 6)

    def test_small_vectors(self):
        # Negative-only channels, short rows and the maximum line buffer width.
        e = self.engines[256]
        for h, w in [(1, 4), (3, 8), (7, 1024)]:
            n = 2 * h * w
            image = np.random.default_rng(w).integers(-128, 0, (2, h, w), dtype=np.int8)
            p = Program(n, 5 * n, Buffer(0, 2, h, w), (Buffer(n, 2, h * 2, w * 2),),
                        (Command(Op.MAXPOOL, 0, SRAM, 2, h, w),
                         Command(Op.RESIZE, SRAM, n, 2, h, w)), b"")
            e.check(p, image, machine.run(pack_fixture(p), image))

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
            self.engines[256].check(p, image, machine.run(pack_fixture(p), image))
        self.assertEqual(len(seen), 7 + 3)  # residuals and non-identity maps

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

    def test_compact_limits(self):
        # Only the last anchor of the four-pixel tail has positive
        # objectness. All class scores tie.
        image = np.zeros((4, 1, 68), np.int8)
        image[0, 0, -1] = 1
        weights = np.zeros((255, 4), np.int8)
        weights[2 * 85 + 4, 0] = 1
        cmd = Command(Op.CONV, 0, image.size, *image.shape, m=255, oh=1, ow=68, k=1, stride=1)
        params = CONV_PARAMS.pack(0, 0, 0, 0, 1.) + weights.tobytes() + bytes(4 * 255)
        p = Program(0, image.size + cmd.output.size, Buffer(0, *image.shape), (cmd.output,), (cmd,), params)
        expected = np.arange(204, dtype=np.uint32)
        expected[-1] |= 1 << 24
        for lanes, engine in self.widths.items():
            for cutoff, n, replay in [(130, 0, 0), (129, 1, 1), (128, 204, 17),
                                      (0, 204, 17), (257, None, 0)]:
                status, arena = engine.launch(p, image, patch={16: 9, 22: cutoff})
                if n is None:
                    self.assertEqual(status[:2], (4, 0))
                    continue
                self.assertEqual(status[0], 0)
                data = arena[image.size:].view("<u4")
                self.assertEqual(data[0], n)
                # One screen group per input word, then all groups for
                # surviving words. A zero cutoff needs no screen.
                self.assertEqual(engine.iterations.value, (17 if cutoff else 0) + replay * (256 // lanes))
                self.assertEqual(engine.words[0] * 4, image.size)
                self.assertEqual(engine.words[3], 1 + 3 * n)
                records = data[1:1 + 3 * n].reshape(-1, 3)
                np.testing.assert_array_equal(np.sort(records[:, 0]), expected[204 - n:])
                np.testing.assert_array_equal(records[:, 1:], 0)
                np.testing.assert_array_equal(data[1 + 3 * n:].view(np.int8), -31)

    def test_rectangular_detector(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from scripts.npu.__main__ import load_model

        photo = Path("samples/bus.jpg")
        for width, height, arm in [(640, 384, False), (512, 640, False), (384, 640, True)]:
            shape = f"{width}x{height}"
            with self.subTest(shape=shape, arm=arm), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                model, graph = load_model("models/yolov5n-int8.onnx", shape, arm_heads=arm)
                plan = compile_graph(graph, 256)
                self.assertEqual(graph.shape, (3, height, width))
                moved = 255 * sum(b.size for b in plan.program.outputs) if arm else 0
                self.assertEqual(plan.useful_macs + moved, self.normal_macs * width * height // (640 * 640))
                host.export(model, graph, folder)
                (folder / "program.flint").write_bytes(plan.data)
                host.prepare(folder, folder, photo, probe=True)
                if width == 512:
                    # The portrait sample keeps every resized pixel and loses 64 pad columns per side.
                    pixels = np.fromfile(folder / "input.bin", np.float32)
                    np.testing.assert_array_equal(pixels, self.source[:, :, :, 64:-64].ravel())
                runner = [BUILD / "runner", "mock.xclbin", "program.flint"]
                subprocess.run([*runner, "images.i8", "512", "1", "probe"],
                               cwd=tmp, check=True, capture_output=True)
                size = host.finish(folder, folder, probe=True)
                with redirect_stdout(StringIO()) as reference:
                    report(photo, folder / "output.bin", size)
                with Image.open(photo) as image:
                    image.save(folder / "frame.ppm")
                run = subprocess.run([*runner, "frame.ppm", "512", "1", "run", "detector.bin"],
                                     cwd=tmp, check=True, capture_output=True, text=True)
                self.assertIn(reference.getvalue(), run.stderr)

    def test_tied_detections(self):
        # Two overlapping boxes tie. Admitting 15 weaker candidates must
        # preserve which one survives, even across sort algorithm cutoffs.
        pred = np.zeros((17, 85), np.float32)
        pred[:, :6] = [10, 10, 8, 8, .1, 1]
        pred[:2, 4] = .9
        pred[1, 0] = 11
        for threshold in (.25, .05):
            _, _, boxes = detections(pred, threshold)
            np.testing.assert_array_equal(boxes, [[7, 6, 15, 14]])

    def test_detector(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, self.graph, folder)
            decoder = host.load(folder / "decode.onnx")
            quantizer = host.load(folder / "quantize.onnx")
            # All objectness codes, equal scores around the threshold,
            # overlapping candidates and ties for the best class.
            synthetic = [np.full_like(head, -128) for head in self.heads]
            for head in synthetic:
                planes = head.reshape(3, 85, -1)
                planes[:, :4] = 48
                planes[:, 4, :256] = np.arange(-128, 128, dtype=np.int8)
                planes[:, 5:7, :256] = 127
            synthetic[0].reshape(255, -1)[4:6, 300:325] = 71
            for w, h, heads, threshold in [
                    (810, 1080, self.heads, .25), (321, 123, synthetic, .25),
                    (987, 645, synthetic, np.nextafter(np.float32(.25), np.float32(1))),
                    (640, 640, self.heads, 1), (640, 371, self.heads, .25),
                    (3, 41, self.heads, .25), (1, 16384, self.heads, .25),
                    (16384, 1, self.heads, .25), (2, 1280, self.heads, .25),
                    (9, 1920, self.heads, .25), (1280, 720, self.heads, .25),
                    (1920, 1080, self.heads, .25), (2560, 91, self.heads, .25),
                    (3840, 119, self.heads, .25)]:
                with self.subTest(width=w, height=h, threshold=threshold):
                    rgb = np.random.default_rng(w).integers(0, 256, (h, w, 3), np.uint8)
                    path = folder / "frame.ppm"
                    image = Image.fromarray(rgb)
                    image.save(path)
                    codes, = quantizer.run(None, {quantizer.get_inputs()[0].name: letterbox(image)})
                    data = subprocess.check_output([BUILD / "detector", folder / "detector.bin",
                                                    path, str(threshold)],
                                                   input=b"".join(x.tobytes() for x in heads))
                    np.testing.assert_array_equal(np.frombuffer(data, np.int8, codes.size), codes.ravel())
                    if (w, h) in ((810, 1080), (640, 640), (1920, 1080)):
                        # A different input calibration must also remap the padding.
                        tables = bytearray((folder / "detector.bin").read_bytes())
                        tables[4:260] = bytes(v ^ 255 for v in tables[4:260])
                        mapped = folder / "mapped.bin"
                        mapped.write_bytes(tables)
                        other = subprocess.check_output([BUILD / "detector", mapped, path, str(threshold)],
                                                        input=b"".join(x.tobytes() for x in heads))
                        np.testing.assert_array_equal(np.frombuffer(other, np.int8, codes.size), ~codes.ravel())
                    feeds = {i.name: x[None] for i, x in zip(decoder.get_inputs(), heads)}
                    prediction, = decoder.run(None, feeds)
                    labels, scores, boxes = detections(prediction, threshold)
                    _, _, left, top, scale = geometry(w, h)
                    boxes[:, ::2] = np.clip((boxes[:, ::2] - left) / scale, 0, w)
                    boxes[:, 1::2] = np.clip((boxes[:, 1::2] - top) / scale, 0, h)
                    actual = np.frombuffer(data[self.image.size:], np.float32).reshape(-1, 6)
                    np.testing.assert_array_equal(actual, np.column_stack((labels, scores, boxes)))

    def test_arm_heads(self):
        graph = import_model(self.model, arm_heads=True)
        plan = compile_graph(graph, 256, 64, order="chain", pin=16)
        self.assertEqual([b.c for b in plan.program.outputs], [64, 128, 256])
        self.assertEqual(graph.dense_outputs, self.graph.outputs)
        layers = [c for c in self.normal.commands if c.op == Op.CONV and c.m == 255]
        self.assertEqual(graph.projections, b"".join(
            self.normal.constants[c.params:c.params + c.constant_bytes(self.normal.constants)]
            for c in layers))
        image, features, decoded = Reference(self.model, graph).check(plan.data, self.source)
        np.testing.assert_array_equal(decoded, self.decoded)
        self.engines[256].check(plan.program, image, features, binary=plan.data)
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, graph, folder)
            tables = folder / "detector.bin"
            dense = folder / "dense.bin"
            dense.write_bytes(tables.read_bytes()[:-len(graph.projections)])
            frame = folder / "sample.ppm"
            with Image.open("samples/bus.jpg") as sample:
                sample.save(frame)

            def compare(heads, inputs, threshold):
                expected = subprocess.check_output([BUILD / "detector", dense, frame, threshold],
                                                   input=b"".join(x.tobytes() for x in heads))
                actual = subprocess.check_output([BUILD / "detector", tables, frame, threshold, "--arm-heads"],
                                                 input=b"".join(x.tobytes() for x in inputs))
                self.assertEqual(actual, expected)
                return actual

            for threshold in (".01", ".25", ".50", "1"):
                compare(self.heads, features, threshold)

            # Halfway coordinates, biases beyond int32 after accumulation,
            # and a finite scale whose product overflows binary32.
            inputs, heads, records = [], [], []
            for cmd, scale in zip(layers, (.5, 1.5, np.finfo(np.float32).max)):
                x = np.full((cmd.c, cmd.h, cmd.w), -128, np.int8)
                x[0, cmd.h // 2, cmd.w // 2] = x[0, -1, -1] = 19
                weights = np.ones((255, cmd.c), np.int8)
                weights[:7, 0] = 2
                weights[4, 0] = 127
                bias = np.full(255, -(2**31), np.int32)
                bias[:6] = [-5, -3, 3, 5, 0, 2**31 - 1]
                params = CONV_PARAMS.pack(17, 1, 7, 0, scale) + weights.tobytes() + bias.tobytes()
                records.append(params)
                inputs.append(x)
                with np.errstate(over="ignore"):
                    heads.append(machine.conv(replace(cmd, params=0), x, params))
            tables.write_bytes(dense.read_bytes() + b"".join(records))
            self.assertGreater(len(compare(heads, inputs, ".25")), self.image.size)

            program = folder / "program.flint"
            for data, args, error in [
                    (plan.data, [dense], "truncated detection projection"),
                    (self.normal_bytes, [tables], "disagree with program outputs"),
                    (plan.data, [tables, "--compact"], "compact output requires FPGA")]:
                program.write_bytes(data)
                failed = subprocess.run([BUILD / "runner", "mock.xclbin", program, frame, "256", "1",
                                         "run", *args], capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(error, failed.stderr)

    def test_stream(self):
        from scripts.yolo.preprocess_yolo import frames
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, self.graph, folder)
            (folder / "program.flint").write_bytes(self.pinned_bytes)
            count = frames(Path("samples/bus.jpg"), folder / "frames", 4)
            command = [BUILD / "runner", "mock.xclbin", "program.flint", "frames", "512", "1",
                       "stream", "detector.bin", str(count), "4", "10"]
            result = subprocess.run(command, cwd=d, check=True, capture_output=True, text=True)
            self.assertIn("FLINT_VERIFY stage=stream status=pass frames=4 sources=3", result.stderr)
            self.assertEqual(result.stderr.count("FLINT_PROGRAM "), 1)
            self.assertFalse((folder / "heads.i8").exists())
            rows = [dict(field.split("=") for field in line.split()[1:])
                    for line in result.stderr.splitlines() if line.startswith("FLINT_FRAME ")]
            self.assertEqual(result.stderr.count("FLINT_DETECTIONS "), len(rows))
            for mode in ("serial", "ordered", "latest"):
                delivered = [r for r in rows if r["mode"] == mode]
                ids = [int(r["id"]) for r in delivered]
                self.assertEqual(ids, sorted(set(ids)))
                self.assertEqual([int(r["source"]) for r in delivered], [i % count for i in ids])
                self.assertEqual([float(r["arrival_ms"]) for r in delivered], [10 * i for i in ids])
                dropped = [int(line.split()[2].split("=")[1]) for line in result.stderr.splitlines()
                           if line.startswith(f"FLINT_DROP mode={mode} ")]
                self.assertEqual(sorted(ids + dropped), list(range(4)))
                self.assertEqual(bool(dropped), mode == "latest")
                summary = next(line for line in result.stderr.splitlines()
                               if line.startswith(f"FLINT_STREAM mode={mode} "))
                self.assertIn(f"period_ms=10 delivered={len(ids)} dropped={len(dropped)} ", summary)
                # The mock kernel takes longer than the entire 30 ms arrival
                # window. The next resize should go straight to the last frame.
                self.assertIn(f" resizes={len(ids)} ", summary)
            packed = subprocess.run([*command, "--compact"], cwd=d, check=True, capture_output=True, text=True)
            self.assertIn("FLINT_VERIFY stage=stream status=pass frames=4 sources=3", packed.stderr)
            (folder / "frames/1.ppm").unlink()
            failed = subprocess.run(command, cwd=d, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn("FLINT_VERIFY", failed.stderr)

    def test_video(self):
        from scripts.yolo.preprocess_yolo import frames
        from scripts.yolo.video import timeline
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, self.graph, folder)
            (folder / "program.flint").write_bytes(self.pinned_bytes)
            frames(Path("samples/bus.jpg"), folder / "frames", 2)
            args = [BUILD / "runner", "mock.xclbin", "program.flint", "frames", "512", "1",
                    "video", "detector.bin"]
            log = subprocess.run([*args, "2", "10"], cwd=d, check=True, capture_output=True, text=True).stderr
            engine, tracks, _ = timeline(log, 2, 10)
            self.assertEqual(engine, "simulation")
            self.assertEqual([len(t) for t in tracks], [2, 2])
            self.assertEqual(log.count("FLINT_PROGRAM "), 1)
            self.assertEqual(log.count("FLINT_DETECTIONS "), 2)
            self.assertFalse((folder / "heads.i8").exists())
            for count, period in [("1", "10"), ("2", "0")]:
                failed = subprocess.run([*args, count, period], cwd=d, capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertNotIn("FLINT_VERIFY", failed.stderr)

    def test_camera(self):
        import select
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, self.graph, folder)
            (folder / "program.flint").write_bytes(self.pinned_bytes)
            with Image.open("samples/bus.jpg") as image:
                image.save(folder / "frame.ppm")
            args = [BUILD / "runner", "mock.xclbin", "program.flint", "-", "512", "1",
                    "camera", "detector.bin"]
            blank = b"P6\n1 1\n255\n\n\x00 "
            with subprocess.Popen(args, cwd=d, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE) as runner:
                runner.stdin.write(blank)
                runner.stdin.flush()
                # A camera client waits for the response before sending another frame.
                self.assertTrue(select.select([runner.stdout], [], [], 30)[0])
                self.assertEqual(runner.stdout.readline(), b"FLINT_DETECTIONS count=0\n")
                output, log = runner.communicate((folder / "frame.ppm").read_bytes(), timeout=30)
                self.assertEqual(runner.returncode, 0, log)
            header, *boxes = output.splitlines()
            self.assertEqual(header, f"FLINT_DETECTIONS count={len(boxes)}".encode())
            self.assertIn(b" label=bus ", output)
            self.assertEqual(log.count(b"FLINT_PROGRAM "), 1)
            self.assertNotIn(b"FLINT_DETECTION", log)
            self.assertFalse((folder / "heads.i8").exists())
            for partial in [blank[:3], blank[:-1]]:
                failed = subprocess.run(args, cwd=d, input=partial, capture_output=True, timeout=30)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(b"FLINT_ERROR stage=runner", failed.stderr)
                self.assertEqual(failed.stdout, b"")

    def test_compare(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            host.export(self.model, self.graph, folder)
            (folder / "program.flint").write_bytes(self.pinned_bytes)
            with Image.open("samples/bus.jpg") as image:
                image.save(folder / "frame.ppm")
            args = [BUILD / "runner", "mock.xclbin", "program.flint", "frame.ppm",
                    "512", "1", "compare", "detector.bin"]
            result = subprocess.run([*args, "1", "2"], cwd=d, check=True, capture_output=True, text=True)
            self.assertIn("FLINT_VERIFY stage=compare status=pass pairs=3", result.stderr)
            self.assertNotIn("FLINT_SPEEDUP", result.stderr)
            rows = [dict(f.split("=") for f in line.split()[1:]) for line in result.stderr.splitlines()
                    if line.startswith("FLINT_COMPARE ")]
            self.assertEqual([r["engine"] for r in rows], ["cpu", "simulation"])
            for row in rows:
                self.assertEqual((row["warmup"], row["runs"]), ("1", "2"))
                total = sum(float(row[k]) for k in ("prepare_ms", "inference_ms", "post_ms"))
                self.assertAlmostEqual(total, float(row["frame_ms"]), delta=.000003)
                self.assertAlmostEqual(1000 / total, float(row["fps"]), delta=.00001)
            # Even a single changed byte that leaves the final boxes intact must fail.
            failed = subprocess.run([*args, "0", "1"], cwd=d, capture_output=True, text=True,
                                    env=dict(os.environ, FLINT_MOCK_CORRUPT="1"))
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("CPU output mismatch", failed.stderr)
            self.assertNotIn("FLINT_COMPARE", failed.stderr)
            # The CPU must reject the same out-of-range ADD records as the device.
            add = next(cmd for cmd in self.pinned.commands if cmd.op == Op.ADD)
            params = len(self.pinned_bytes) - len(self.pinned.constants) + add.params
            for word, value in [(0, 1 << 24), (0, 1 << 31), (1, 24), (257, 1 << 31)]:
                code = bytearray(self.pinned_bytes)
                np.frombuffer(code, "<u4", offset=params)[word] = value
                (folder / "program.flint").write_bytes(code)
                failed = subprocess.run([*args, "0", "1"], cwd=d, capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn("invalid CPU addition", failed.stderr)

    def test_runner(self):
        with TemporaryDirectory() as d:
            folder = Path(d)

            def invoke(cus, *options, input_path="images.i8", check=True):
                runner = BUILD / ("runner" if cus == 1 else "runner-dual")
                args = [runner, "mock.xclbin", "program.flint", input_path, "512", str(cus), *options]
                return subprocess.run(args, cwd=d, check=check, capture_output=True, text=True)

            host.export(self.model, self.graph, folder)
            (folder / "program.flint").write_bytes(self.pinned_bytes)
            host.prepare(folder, folder, Path("samples/bus.jpg"), probe=True)
            size = len(self.pinned_bytes)
            for cus in (1, 2):
                probe = invoke(cus, "probe")
                self.assertEqual(probe.stdout, "")
                self.assertIn(f"program_bytes={size} commands={len(self.pinned.commands)} "
                              f"cus={cus} upload_bytes={(size + 31) // 32 * 32}\n", probe.stderr)
                self.assertIn("FLINT_IO input_bytes=1228800 head_bytes=2142000 status_bytes=16\n", probe.stderr)
                for phase, pinned in [("cold", self.pinned.resident), ("warm", 0)]:
                    self.assertIn(f"FLINT_BATCH phase={phase} frames={cus} batch_ms=", probe.stderr)
                    for cu in range(1, cus + 1):
                        self.assertIn(f"FLINT_CU cu={cu} phase={phase} status=0 pc={len(self.pinned.commands)} "
                                      f"pinned_load_bytes={pinned} capacity_bytes=524288\n", probe.stderr)
                host.finish(folder, folder, probe=True)
                self.assertEqual((folder / "output.bin").read_bytes(), self.decoded.tobytes())
                self.assertEqual((folder / "heads.i8").read_bytes(),
                                 b"".join(y.tobytes() for y in (*self.heads, *self.expected)))
            # Inference consumes original RGB, then reads mapped INT8 heads in place.
            reference = subprocess.check_output([sys.executable, "scripts/yolo/postprocess_yolo.py",
                                                  "samples/bus.jpg", folder / "output.bin"], text=True)
            (folder / "heads.i8").unlink()
            with Image.open("samples/bus.jpg") as image:
                image.save(folder / "input.ppm")
            detect = (1, "run", "detector.bin")
            result = invoke(*detect, input_path="input.ppm")
            self.assertIn(reference, result.stderr)
            self.assertIn("FLINT_FRAME width=810 height=1080", result.stderr)
            compact = invoke(*detect, "--compact", input_path="input.ppm")
            self.assertIn(reference, compact.stderr)
            self.assertIn("FLINT_COMPACT candidates=50 head_bytes=612", compact.stderr)
            self.assertFalse((folder / "heads.i8").exists())
            (folder / "input.ppm").write_bytes(b"P6\n640 640\n255\n")
            self.assertIn("truncated PPM", invoke(*detect, input_path="input.ppm", check=False).stderr)
            # The benchmark retains full head readback for comparison with the probe.
            (folder / "reference.onnx").unlink()
            host.prepare(folder, folder, Path("samples/bus.jpg"), probe=False)
            for cus, *tail in [(2, "benchmark", "0", "3", "2"), (1, "benchmark", "1", "1", "1")]:
                result = invoke(cus, *tail)
                self.assertEqual(result.stdout, "")
                lines = result.stderr.splitlines()
                self.assertTrue(all(line.startswith("FLINT_") for line in lines))
                bench = [line for line in lines if line.startswith("FLINT_BENCHMARK ")]
                warmup, runs, workers = map(int, tail[1:])
                batches = (runs + workers - 1) // workers
                self.assertEqual(len(bench), 1)
                self.assertTrue(bench[0].startswith(f"FLINT_BENCHMARK runs={runs} warmup={warmup} "
                                                   f"inflight={workers} batches={batches} "))
                stats = dict(field.split("=") for field in bench[0].split()[1:])
                self.assertGreater(float(stats["batch_p50_ms"]), 0)
                self.assertGreaterEqual(float(stats["batch_p95_ms"]), float(stats["batch_p50_ms"]))
                self.assertAlmostEqual(float(stats["fps"]), 1000 * runs / float(stats["total_ms"]), delta=.001)
                host.finish(folder, folder, probe=False)
                self.assertEqual((folder / "output.bin").read_bytes(), self.decoded.tobytes())
            for args in [(1, "probe"), (1, "benchmark", "0", "0", "1"),
                         (1, "benchmark", "1", "2", "2"), (2, "benchmark", "1", "1", "2")]:
                self.assertNotEqual(invoke(*args, check=False).returncode, 0)
            (folder / "heads.i8").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "head bytes"):
                host.finish(folder, folder, probe=False)
            code = np.frombuffer(self.normal_bytes, "<u4").copy()
            # Skip the producer by reading a valid but unwritten DDR region.
            code[8 + 4 * (1 + len(self.normal.outputs)) + 1] = self.normal.image.end
            (folder / "program.flint").write_bytes(code.tobytes())
            failed = invoke(1, "probe", check=False)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("FLINT_ERROR stage=runner read before write", failed.stderr)
