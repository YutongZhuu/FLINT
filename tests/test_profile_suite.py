"""Exercise the comment generator with synthetic run directories and XRT outputs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from native_engine import pack_fixture
from scripts import profile_suite as suite
from scripts.npu.isa import Buffer, Command, Op, Program


class TestProfileSuite(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="flint runs ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "run.test"
        profile = self.folder / "profile"
        profile.mkdir(parents=True)
        self.summary = profile / "profile_summary.csv"
        self.summary.write_text("Host,private.machine\nBinary,/private/path/flint_npu.xclbin\n"
                                "Compute Unit,Memory Stalls (%)\nflint_npu_1,7.8\n"
                                "flint_npu_2,8.4\nm_axi_gmem0,42\nm_axi_gmem1,55\nm_axi_gmem2,1\n")
        program = Program(256 * 1024, 8, Buffer(0, 1, 1, 4), (Buffer(4, 1, 1, 4),),
                          (Command(Op.COPY, 0, 4, 1, 1, 4),), b"")
        (self.folder / "program.flint").write_bytes(pack_fixture(program))
        (self.folder / "output.bin").write_bytes(b"verified")
        self.flags = ("--kib", "256", "--order", "chain", "--policy", "reuse", "--pin", "16",
                      "--shape", "640x384", "--copy", "--arm-heads")
        self.plan = {"schedule": dict(order="chain", policy="reuse", pin=16, copy=True,
                                      shape="640x384", rows=64, tile_mask=1, arm_heads=True),
                     "tiled": [["x", 2]],
                     "summary": {"commands": 200, "ddr_total": 27587668, "useful_mac_per_byte": 80.98}}
        (self.folder / "plan.json").write_text(json.dumps(self.plan))
        self.firmware = dict(profile="counters", abi="npu-v1", cus="2", sram_kib="256", xclbin_sha256="abcd")
        build = patch.object(suite, "BUILD", self.root)
        build.start()
        self.addCleanup(build.stop)

    def run_board(self, action, *args, **settings):
        if action == "health":
            return self.firmware
        log = "FLINT_FIRMWARE " + " ".join(f"{k}={v}" for k, v in self.firmware.items()) + "\n"
        if action != "probe":
            log += (f"FLINT_BENCHMARK runs={settings['RUNS']} warmup={settings['WARMUP']} "
                    f"inflight={1 + settings['ASYNC']} fps=3.25 batch_p50_ms=307 batch_p95_ms=310\n")
        (self.folder / "run.log").write_text(log)
        return self.folder

    def test_reject_changed_firmware(self):
        for change_at in ("probe", "benchmark", "profile"):
            def swap(action, *args, **settings):
                folder = self.run_board(action, *args, **settings)
                if action == change_at:
                    log = folder / "run.log"
                    log.write_text(log.read_text().replace("xclbin_sha256=abcd", "xclbin_sha256=ef01"))
                return folder

            with self.subTest(action=change_at), patch.object(suite, "run", side_effect=swap):
                with self.assertRaisesRegex(ValueError, "Firmware changed"):
                    suite.collect()

    def test_board_loads_hashed_copy(self):
        # Replace the active image just before the stand-in runner opens its path.
        active = self.root / "active"
        active.mkdir()
        (active / "build-info").write_text("counters npu-v1 256 1\n")
        (active / "flint.xclbin").write_bytes(b"original")
        (self.root / "request").write_text("probe 1 1 1\n")
        script = Path("scripts/kv260/run.sh").read_text()
        (self.root / "run.sh").write_text(script.replace("/lib/firmware/xilinx/flint", '"$runtime/active"'))
        runner = self.root / "npu_runner"
        runner.write_text('#!/bin/bash\nset -e\necho replacement > ../active/flint.xclbin\ncat "$1" > loaded\n')
        runner.chmod(0o755)
        if not shutil.which("sha256sum"):
            tool = self.root / "sha256sum"
            tool.write_text('#!/bin/bash\nexec shasum -a 256 "$@"\n')
            tool.chmod(0o755)
        subprocess.run(["bash", "run.sh"], cwd=self.root, capture_output=True, check=True,
                       env=dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}"))
        results = self.root / "results"
        self.assertEqual((results / "loaded").read_bytes(), b"original")
        logged = suite.record((results / "run.log").read_text(), "FLINT_FIRMWARE")
        self.assertEqual(logged["xclbin_sha256"], hashlib.sha256(b"original").hexdigest())

    def test_two_cus(self):
        with patch.object(suite, "run", side_effect=self.run_board) as run:
            comment = suite.collect()
        run.assert_any_call("benchmark", *self.flags, "--rows", "0", ASYNC=0, RUNS=50, WARMUP=3)
        self.assertIn("Arm projection inputs", comment)
        self.assertIn("--rows 64 --tile-mask 1`", comment)
        run.assert_any_call("profile", ASYNC=1, RUNS=12, WARMUP=1)
        self.assertIn("| Dual | 2 | 100 | 3.25 |", comment)
        self.assertIn("27.588 | 80.980", comment)
        self.assertIn("8 expected launches and 8 estimated gmem1 reads per active CU", comment)
        self.assertIn("flint_npu_2,8.4", comment)
        for excluded in ("private", "missing markers", str(self.root)):
            self.assertNotIn(excluded, comment)

    def test_distinct_controls(self):
        for rows, controls in [(0, (64, 32)), (32, (0, 64)), (8, (0, 64))]:
            self.plan["schedule"].update(rows=rows, tile_mask=None)
            self.plan["tiled"] = [["x", 2]] if rows else []
            (self.folder / "plan.json").write_text(json.dumps(self.plan))
            with self.subTest(rows=rows), patch.object(suite, "run", side_effect=self.run_board) as run:
                suite.collect()
                run.assert_any_call("benchmark", *self.flags, "--rows", str(controls[0]), ASYNC=0, RUNS=50, WARMUP=3)
                for limit in controls:
                    run.assert_any_call("profile", *self.flags, "--rows", str(limit), ASYNC=0, RUNS=6, WARMUP=1)

    def test_single_cu_parameter_counters(self):
        self.firmware.update(cus="1")
        self.summary.write_text("Compute Units: Stall Information\n"
                                "KV260-0,flint_npu_1/m_axi_gmem0,,HP1,READ,3814368,1158,6,0.032,64,\n"
                                "m_axi_gmem1,55\nm_axi_gmem2,1\n")
        with patch.object(suite, "run", side_effect=self.run_board) as run:
            comment = suite.collect()
        self.assertNotIn("Dual", comment)
        for label, rows in (("Untiled", "0"), ("32-row tiles", "32")):
            run.assert_any_call("profile", *self.flags, "--rows", rows, ASYNC=0, RUNS=6, WARMUP=1)
            self.assertIn(f"XRT · 1 CU · {label}", comment)
        self.assertEqual(comment.count("HP1,READ,3814368,"), 3)
        self.assertEqual(comment.count("8 expected launches"), 3)

    def test_single_cu_and_incomplete_counters(self):
        self.firmware.update(cus="1", profile="trace")
        self.summary.write_text("Compute Unit,Calls\nflint_npu_1,2\n" * 800)
        with patch.object(suite, "run", side_effect=self.run_board) as run:
            comment = suite.collect()
        run.assert_any_call("profile", ASYNC=0, RUNS=1, WARMUP=0)
        self.assertNotIn("Dual", comment)
        self.assertIn("missing markers", comment)
        self.assertIn("excerpt truncated", comment)
        self.assertLess(len(comment), 8000)

    def test_reject_mismatched_output(self):
        def mismatch(action, *args, **settings):
            if action == "benchmark":
                (self.folder / "output.bin").write_bytes(b"wrong")
            return self.run_board(action, *args, **settings)

        with patch.object(suite, "run", side_effect=mismatch), self.assertRaisesRegex(ValueError, "differs"):
            suite.collect()

    def test_reject_changed_boundary(self):
        def mismatch(action, *args, **settings):
            folder = self.run_board(action, *args, **settings)
            if args:
                program = Program(256 * 1024, 8, Buffer(0, 1, 1, 4), (Buffer(4, 1, 2, 2),),
                                  (Command(Op.COPY, 0, 4, 1, 1, 4),), b"")
                (folder / "program.flint").write_bytes(pack_fixture(program))
            return folder

        with patch.object(suite, "run", side_effect=mismatch), self.assertRaisesRegex(ValueError, "output shapes"):
            suite.collect()

    def test_reports_require_matching_firmware(self):
        reports = self.root / "reports"
        reports.mkdir()
        (reports / "SHA256SUMS").write_text("abcd  flint.xclbin\n")
        (reports / "multiply_csynth.rpt").write_text("| MacLoop | 128 | 1 |\n")
        self.assertNotIn("MacLoop", suite.build_summary("other"))
        self.assertIn("MacLoop", suite.build_summary("abcd"))
        (reports / "summary.txt").write_text(
            "FLINT_HLS loop=Copy achieved_ii=1\n" * 200 +
            "FLINT_HLS loop=WindowLoop achieved_ii=1\n"
            "FLINT_HLS loop=MacLoop achieved_ii=2\nFLINT_TIMING check=setup worst_slack_ns=0.120\n")
        self.assertNotIn("worst_slack_ns", suite.build_summary("other"))
        comment = suite.build_summary("abcd")
        self.assertIn("MacLoop achieved_ii=2", comment)
        self.assertIn("WindowLoop achieved_ii=1", comment)
        self.assertIn("worst_slack_ns=0.120", comment)
        self.assertIn("excerpt truncated", comment)
