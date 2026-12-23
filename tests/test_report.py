import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from PIL import Image

from scripts.yolo.report import render
from scripts.yolo import video


class TestReport(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.source = self.path / "input.ppm"
        self.image = Image.new("RGB", (300, 160), (128, 64, 12))
        self.image.save(self.source)
        (self.path / "plan.json").write_text('{"schedule":{"arm_heads":false,"shape":"640x384"}}')

    def run_log(self, log, mode="compare"):
        (self.path / "run.log").write_text(log)
        render(self.source, self.path, mode)

    def test_overlay(self):
        self.run_log("FLINT_DETECTIONS count=1\nFLINT_DETECTION class_id=9 label='traffic light' "
                     "score=0.9000 box_xyxy=50,20,75,80", "run")
        svg = ElementTree.parse(self.path / "detections.svg")
        self.assertEqual(svg.find(".//{*}text").text, "traffic light 90%")
        box = svg.find(".//{*}rect")
        self.assertEqual([float(box.get(k)) for k in ("x", "y", "width", "height")], [50, 20, 25, 60])
        data = svg.find(".//{*}image").get("href").split(",")[1]
        with Image.open(BytesIO(base64.b64decode(data))) as pixels:
            self.assertEqual(pixels.tobytes(), self.image.tobytes())
        self.assertFalse((self.path / "comparison.html").exists())

    def test_labels_at_image_edge(self):
        self.run_log("FLINT_DETECTIONS count=2\n"
                     "FLINT_DETECTION class_id=0 score=0.9 box_xyxy=270,0,300,40\n"
                     "FLINT_DETECTION class_id=5 score=0.7 box_xyxy=271,1,300,150", "run")
        svg = ElementTree.parse(self.path / "detections.svg")
        labels = []
        for group in svg.findall(".//{*}g[{*}text]"):
            pos = group.get("transform").removeprefix("translate(").removesuffix(")")
            x, y = map(float, pos.split())
            rect = group.find("{*}rect")
            labels.append((x, y, x + float(rect.get("width")), y + float(rect.get("height"))))
        a, b = labels
        self.assertTrue(all(0 <= x < r <= 900 and 0 <= y < d <= 480 for x, y, r, d in labels))
        self.assertTrue(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    def test_comparison(self):
        log = ("FLINT_COMPARE engine=cpu runs=2 warmup=1 prepare_ms=1 inference_ms=98 post_ms=1 frame_ms=100 fps=10\n"
               "FLINT_COMPARE engine=simulation runs=2 warmup=1 prepare_ms=1 inference_ms=48 post_ms=1 frame_ms=50 fps=20\n"
               "FLINT_VERIFY stage=compare status=pass pairs=3\nFLINT_DETECTIONS count=0\n")
        self.run_log(log)
        page = self.path / "comparison.html"
        self.assertIn("No detections", page.read_text())
        self.assertNotIn("2.00×", page.read_text())
        hardware = log.replace("simulation", "fpga") + "FLINT_SPEEDUP scope=rgb_to_boxes ratio=2.0000\n"
        self.run_log(hardware)
        self.assertIn("2.00×", page.read_text())
        for old, new in [("count=0", "count=1"), ("pairs=3", "pairs=2"), ("fps=20", "fps=nan"),
                         ("ratio=2", "ratio=3"), ("post_ms=1", "post_ms=5"), ("pass", "fail")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                self.run_log(hardware.replace(old, new))

    def test_video(self):
        frames = self.path / "frames"
        frames.mkdir()
        for i in range(2):
            self.image.save(frames / f"{i}.ppm")
        log = ("FLINT_VIDEO engine=simulation\n"
               "FLINT_FRAME mode=cpu id=0 source=0 arrival_ms=0 age_ms=250\n"
               "FLINT_FRAME mode=cpu id=1 source=1 arrival_ms=100 age_ms=400\n"
               "FLINT_STREAM mode=cpu period_ms=100 delivered=2 dropped=0 total_ms=500 fps=4\n"
               "FLINT_FRAME mode=ordered id=0 source=0 arrival_ms=0 age_ms=80\n"
               "FLINT_FRAME mode=ordered id=1 source=1 arrival_ms=100 age_ms=100\n"
               "FLINT_STREAM mode=ordered period_ms=100 delivered=2 dropped=0 total_ms=200 fps=10\n"
               "FLINT_DETECTIONS count=0\nFLINT_DETECTIONS count=1\n"
               "FLINT_DETECTION class_id=0 score=0.75 box_xyxy=10,20,75,80\n"
               "FLINT_VERIFY stage=video status=pass frames=2 sources=2\n")
        self.assertEqual(video.timeline(log, 2, 100)[1], [[250, 500], [80, 200]])
        for engine, title in [("simulation", "FPGA simulation"), ("fpga", "FPGA pipeline")]:
            (self.path / "run.log").write_text(log.replace("simulation", engine))
            video.render(frames, self.path, 100)
            page = (self.path / "video.html").read_text()
            self.assertIn(title, page)
            self.assertEqual(page.count("data:image/jpeg;base64,"), 2)
            self.assertEqual(page.count("person 75%"), 1)
        for old, new in [("id=0", "id=1"), ("source=0", "source=1"), ("age_ms=400", "age_ms=nan"),
                         ("age_ms=400", "age_ms=5"), ("arrival_ms=100", "arrival_ms=200"),
                         ("delivered=2", "delivered=1"), ("dropped=0", "dropped=1"), ("fps=4", "fps=5"),
                         ("pass", "fail"), ("count=0\nFLINT_DETECTIONS count=1", "count=1\nFLINT_DETECTIONS count=0")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                (self.path / "run.log").write_text(log.replace(old, new))
                video.render(frames, self.path, 100)
