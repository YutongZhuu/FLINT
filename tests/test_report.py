import base64
from io import BytesIO
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from PIL import Image

from scripts.yolo import preprocess_yolo, video
from scripts.yolo.report import render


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

    def test_video_staging(self):
        from imageio_ffmpeg import get_ffmpeg_exe
        clip = self.path / "10 bit.mkv"
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "lavfi",
                        "-i", "testsrc2=size=64x64:rate=5", "-frames:v", "3", "-pix_fmt",
                        "yuv420p10le", "-c:v", "ffv1", str(clip)], check=True)
        frames = self.path / "frames"
        self.assertEqual(preprocess_yolo.video(clip, frames, 5, 200), 3)
        for i in range(3):
            pixels = (frames / f"{i}.ppm").read_bytes()
            self.assertTrue(pixels.startswith(b"P6\n64 64\n255\n"))
            self.assertEqual(len(pixels.split(b"\n", 3)[3]), 3 * 64 * 64)

    def test_video(self):
        from imageio_ffmpeg import get_ffmpeg_exe
        frames = self.path / "frames"
        frames.mkdir()
        for i in range(2):
            self.image.save(frames / f"{i}.ppm")
        log = ("FLINT_VIDEO engine=simulation\n"
               "FLINT_FRAME mode=cpu id=0 source=0 arrival_ms=0 age_ms=250\n"
               "FLINT_FRAME mode=cpu id=1 source=1 arrival_ms=100 age_ms=400\n"
               "FLINT_STREAM mode=cpu period_ms=100 delivered=2 dropped=0 total_ms=625 fps=3.2\n"
               "FLINT_FRAME mode=ordered id=0 source=0 arrival_ms=0 age_ms=80\n"
               "FLINT_FRAME mode=ordered id=1 source=1 arrival_ms=100 age_ms=100\n"
               "FLINT_STREAM mode=ordered period_ms=100 delivered=2 dropped=0 total_ms=200 fps=10\n"
               "FLINT_DETECTIONS count=0\nFLINT_DETECTIONS count=1\n"
               "FLINT_DETECTION class_id=0 score=0.75 box_xyxy=10,20,75,80\n"
               "FLINT_VERIFY stage=video status=pass frames=2 sources=2\n")
        self.assertEqual(video.timeline(log, 2, 100)[1], [[250, 500], [80, 200]])
        short = (log.replace("period_ms=100", "period_ms=1").replace("arrival_ms=100", "arrival_ms=1")
                 .replace("age_ms=250", "age_ms=12").replace("age_ms=400", "age_ms=29")
                 .replace("total_ms=625 fps=3.2", "total_ms=30.001 fps=66.666"))
        self.assertEqual(video.timeline(short, 2, 1)[2], ["66.67", "10.00"])
        for engine in ("simulation", "fpga"):
            (self.path / "run.log").write_text(log.replace("simulation", engine))
            video.render(frames, self.path, 100)
        for name, expected in [("cpu", [.25, .5]), ("simulation", [.08, .2]), ("fpga", [.08, .2])]:
            result = subprocess.run([get_ffmpeg_exe(), "-nostdin", "-i", str(self.path / f"{name}.mp4"),
                                     "-vf", "showinfo", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                                     "-f", "rawvideo", "-"], capture_output=True, check=True)
            times = [float(t) for t in re.findall(rb"pts_time:([\d.]+)", result.stderr)]
            self.assertEqual(times[:3], [0, *expected])
            size = len(self.image.tobytes())
            self.assertLess(max(result.stdout[:size]), 10)
            # Green border is absent on the empty frame and visible on the next one.
            offset = (20 * self.image.width + 40) * 3 + 1
            self.assertLess(result.stdout[size + offset], 90)
            self.assertGreater(result.stdout[2 * size + offset], 150)
        for old, new in [("id=0", "id=1"), ("source=0", "source=1"), ("age_ms=400", "age_ms=nan"),
                         ("age_ms=400", "age_ms=5"), ("arrival_ms=100", "arrival_ms=200"),
                         ("delivered=2", "delivered=1"), ("dropped=0", "dropped=1"), ("fps=3.2", "fps=4"),
                         ("pass", "fail"), ("count=0\nFLINT_DETECTIONS count=1", "count=1\nFLINT_DETECTIONS count=0")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                (self.path / "run.log").write_text(log.replace(old, new))
                video.render(frames, self.path, 100)
