"""Exercise the KV260 deployment boundary without SSH, root or an FPGA."""
import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from scripts.kv260 import camera, deploy, health


def bundle(extra=None, corrupt=False):
    files = {"flint.bit.bin": b"bitstream", "flint.dtbo": b"overlay", "flint.xclbin": b"xclbin",
             "shell.json": b'{"shell_type":"XRT_FLAT","num_slots":"1"}',
             "build-info": b"0 npu-v1 256 2\n"}
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()).encode()
    if corrupt:
        files["flint.xclbin"] = b"changed"
    out = BytesIO()
    with tarfile.open(mode="w:gz", fileobj=out) as archive:
        for name, data in files.items():
            item = tarfile.TarInfo("./" + name)
            item.size = len(data)
            archive.addfile(item, BytesIO(data))
        if extra:
            archive.addfile(extra)
    out.seek(0)
    return out


class TestHealth(unittest.TestCase):
    @patch.object(health, "output")
    def test_active_overlay(self, output):
        with TemporaryDirectory() as tmp, patch.multiple(
                health, overlays=Path(tmp), manager=Path(tmp) / "state"):
            slot = Path(tmp) / "slot0"
            slot.mkdir()
            (slot / "path").write_text("flint.dtbo\n")
            (slot / "status").write_text("applied\n")
            health.manager.write_text("operating\n")
            output.side_effect = subprocess.CalledProcessError(1, "xmutil")
            self.assertIn("configfs", health.active_app())
            output.assert_called_once_with("xmutil", "listapps", stderr=subprocess.STDOUT)
            for path, value in [(slot / "path", "other.dtbo"), (slot / "status", "unapplied"),
                                (health.manager, "error")]:
                old = path.read_text()
                path.write_text(value)
                with self.assertRaises(ValueError):
                    health.active_app()
                path.write_text(old)
            output.side_effect = None
            output.return_value = "other XRT_FLAT 0"
            with self.assertRaisesRegex(ValueError, "slot 0"):
                health.active_app()
            output.return_value = "flint XRT_FLAT 0,"
            self.assertIn("slot 0", health.active_app())


class TestDeployment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.active = self.root / "flint"
        self.active.mkdir()
        (self.active / "old").write_bytes(b"previous")
        root = patch.object(deploy, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)

    @patch.object(deploy, "xmutil")
    def test_install_only_firmware(self, xmutil):
        deploy.deploy(bundle())
        self.assertEqual({f.name for f in self.active.iterdir()}, {*deploy.FILES, "SHA256SUMS"})
        self.assertEqual((self.root / ".flint.previous/old").read_bytes(), b"previous")
        self.assertEqual(xmutil.call_args_list, [
            call("listapps"), call("unloadapp"), call("loadapp", "flint"), call("listapps")])

    @patch.object(deploy, "xmutil")
    def test_reject_before_unload(self, xmutil):
        link = tarfile.TarInfo("flint.dtbo")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/shadow"
        for data in [bundle(corrupt=True), bundle(tarfile.TarInfo("../escape")),
                     bundle(tarfile.TarInfo("build-info")), bundle(link), BytesIO(b"")]:
            with self.assertRaises((ValueError, tarfile.TarError)):
                deploy.deploy(data)
        xmutil.assert_not_called()
        self.assertEqual((self.active / "old").read_bytes(), b"previous")

    @patch.object(deploy, "xmutil")
    def test_restore_previous_on_failed_rename(self, xmutil):
        with patch.object(Path, "rename", side_effect=OSError("busy")):
            with self.assertRaisesRegex(OSError, "busy"):
                deploy.deploy(bundle())
        self.assertEqual((self.active / "old").read_bytes(), b"previous")
        self.assertEqual(xmutil.call_args_list[-1], call("loadapp", "flint"))

    @patch.object(deploy, "xmutil")
    def test_restore_previous_on_failed_load(self, xmutil):
        xmutil.side_effect = [None, None, subprocess.CalledProcessError(1, "xmutil"), None]
        with self.assertRaises(subprocess.CalledProcessError):
            deploy.deploy(bundle())
        self.assertEqual((self.active / "old").read_bytes(), b"previous")
        self.assertEqual(xmutil.call_args_list[-2:], [call("loadapp", "flint")] * 2)


class TestWorkflow(unittest.TestCase):
    def test_camera_boxes(self):
        cv, frame = Mock(), Mock(shape=(480, 640, 3))
        cv.imencode.return_value = True, b"P6\n1 1\n255\nabc"
        runner = Mock(stdin=BytesIO(), stdout=BytesIO(
            b"FLINT_DETECTIONS count=1\n"
            b"FLINT_DETECTION class_id=9 label='traffic light' score=0.92 box_xyxy=1.1,2.7,5.0,8.1\n"
            b"FLINT_DETECTIONS count=0\nFLINT_DETECTIONS count=1\n"))
        boxes, _ = camera.detect(cv, runner, frame, b"F")
        cv.imencode.assert_called_once_with(".ppm", frame)
        self.assertEqual(camera.detect(cv, runner, object(), b"C")[0], [])
        ppm = cv.imencode.return_value[1]
        self.assertEqual(runner.stdin.getvalue(), b"F" + ppm + b"C" + ppm)
        cv.rectangle.assert_not_called()
        camera.present(cv, frame, boxes, "CPU")
        self.assertEqual(cv.rectangle.call_args_list[0].args[:3], (frame, (1, 3), (5, 8)))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            camera.detect(cv, runner, object(), b"F")

    @patch.object(camera, "present")
    @patch.object(camera, "ThreadPoolExecutor")
    @patch.object(camera.subprocess, "Popen")
    def test_camera_preview(self, popen, pool, present):
        cv, worker = Mock(), pool.return_value.__enter__.return_value
        frames = [Mock(shape=(480, 640, 3)) for _ in range(10)]
        cv.VideoCapture.return_value.read.side_effect = [(True, frame) for frame in frames]
        cv.getWindowProperty.return_value = 1
        # Switch twice before the first reply. Later, hold a result for two frames.
        cv.waitKey.side_effect = [-1, ord("c"), ord("F"), -1, -1, -1, -1, -1, ord("C"), -1, ord("q")]
        replies = [Mock() for _ in range(7)]
        for i, reply in enumerate(replies):
            reply.done.return_value = True
            reply.result.return_value = ([] if i == 2 else [i]), 80
        replies[0].done.side_effect = [False, False, True]
        replies[2].done.side_effect = [False, True]
        worker.submit.side_effect = replies
        with patch.object(camera, "monotonic", side_effect=[1., 1.25, 1.5, 3.]):
            camera.show(cv, 0, ["runner"])
        popen.assert_called_once()
        shown = [c.args for c in present.call_args_list]
        self.assertEqual([row[1] for row in shown], frames)
        self.assertEqual([row[2] for row in shown], [[], [], [], [], [1], [1], [], [3], [], [5]])
        self.assertIn("4.0 updates/s", shown[6][3])
        self.assertEqual(shown[9][3].split(), "CPU -- updates/s 80 ms".split())
        jobs = [c.args for c in worker.submit.call_args_list]
        self.assertEqual([job[-1] for job in jobs], [b"F"] * 5 + [b"C"] * 2)
        self.assertEqual([job[-2] for job in jobs], [frames[i].copy.return_value for i in (0, 3, 4, 6, 7, 8, 9)])
        cv.VideoCapture.return_value.release.assert_called_once()
        cv.destroyAllWindows.assert_called_once()

    def test_detector_bundle_survives_concurrent_build(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree("scripts/kv260", root / "scripts/kv260")
            shutil.copy("scripts/flint.sh", root / "scripts")
            current = root / "build/kv260"
            current.mkdir(parents=True)
            for name in ("npu_runner", "program.flint", "detector.bin", "commands.txt", "plan.json", "traffic.csv"):
                (current / name).write_text("original")
            (current / "npu_runner").chmod(0o755)
            prep = root / ".venv/bin/python"
            prep.parent.mkdir(parents=True)
            prep.write_text("""#!/bin/bash
set -e
mv build/kv260 build/old
mkdir build/kv260
for f in npu_runner detector.bin program.flint; do echo changed >build/kv260/$f; done
touch "$4"
""")
            prep.chmod(0o755)
            ssh = root / "ssh"
            ssh.write_text("""#!/bin/bash
set -e
tar -xzf - npu_runner detector.bin program.flint
echo 'FLINT_DETECTIONS count=0' >run.log
tar -czf - run.log
""")
            ssh.chmod(0o755)
            env = {"KV260_HOST": "board", "PATH": str(root) + os.pathsep + os.environ["PATH"]}
            subprocess.run(["./scripts/flint.sh", "run"], cwd=root, check=True, env=env, capture_output=True)
            for name in ("program.flint", "detector.bin", "npu_runner"):
                self.assertEqual((root / name).read_text(), "original")

    def test_deployment_modes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copy("Makefile", root)
            shutil.copy("scripts/flint.sh", root / "scripts")
            shutil.copytree("scripts/kv260", root / "scripts/kv260")
            ssh = root / "ssh"
            ssh.write_text("""#!/bin/bash
set -eu
[[ $2 == -- && $3 == board ]]
echo "$1 $4" >> calls
case "$4" in
  'sudo /bin/bash -s '*) bash -n <<< "$4" ;;
  'test -x /usr/local/sbin/flint-hls-deploy') exit "${PROBE:-0}" ;;
  'sudo -n /usr/local/sbin/flint-hls-deploy && xbutil examine') cat > received ;;
  *)
    tty=$1
    sudo() {
      [[ $tty == -t && $1 == /usr/bin/python3 && $2 == -I && $3 == -c ]] || exit 4
      [[ $4 == "$(cat scripts/kv260/deploy.py)" ]] || exit 4
      cat > received
      return "$RESULT"
    }
    xbutil() { touch examined; }
    eval "$4" ;;
esac
""")
            ssh.chmod(0o755)
            env = {"KV260_HOST": "board", "PATH": str(root) + os.pathsep + os.environ["PATH"]}
            subprocess.run(["make", "hls-deploy-setup"], cwd=root, check=True, env=env, capture_output=True)
            setup = (root / "calls").read_text()
            self.assertTrue(setup.startswith("-t sudo /bin/bash -s "))
            self.assertIn(Path("scripts/kv260/deploy.py").read_text().strip(), setup)
            payload = bundle().getvalue()
            (root / "build").mkdir()
            (root / "build/firmware.tar.gz").write_bytes(payload)
            subprocess.run(["make", "hls-deploy"], cwd=root, check=True, env=env, capture_output=True)
            self.assertIn("-T sudo -n /usr/local/sbin/flint-hls-deploy", (root / "calls").read_text())
            self.assertEqual((root / "received").read_bytes(), payload)
            self.assertFalse(list((root / "build").glob(".flint.*")))
            for result in (1, 0):
                (root / "received").unlink()
                run = subprocess.run(["make", "hls-deploy"], cwd=root, capture_output=True,
                                     env=dict(env, PROBE="1", RESULT=str(result)))
                self.assertEqual(run.returncode == 0, result == 0, run.stderr)
                self.assertEqual((root / "examined").exists(), result == 0)
                self.assertEqual((root / "received").read_bytes(), payload)
                self.assertFalse(list(root.glob("flint.*")))
