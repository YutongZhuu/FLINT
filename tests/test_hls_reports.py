"""Exercise the remote build and report fetch with local stand-ins for Vitis and SSH."""
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest


def tool(path, body):
    path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
    path.chmod(0o755)


class TestHLSReports(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "flint/hls/job"
        self.job.mkdir(parents=True)
        (self.job / "pid").write_text("1")
        (self.job / "vitis.env").write_text(
            "VITIS_SETTINGS=/dev/null\nPLATFORM=vitis.env\nDEVICE_TREE_REPO=.\n")
        shutil.copytree("hw/hls", self.job / "hw/hls")
        shutil.copytree("scripts/vitis", self.job / "scripts/vitis")
        shutil.copytree("scripts/kv260", self.root / "scripts/kv260")
        shutil.copy("scripts/flint.sh", self.root / "scripts")
        tools = self.root / "bin"
        tools.mkdir()
        self.env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", VITIS_HOST="mock",
                        SRAM_KIB="", CUS="", MAC_CHANNELS="")
        for name in ("flock", "xsct", "dtc", "xclbinutil", "bootgen"):
            tool(tools / name, "exit 0")
        tool(tools / "ssh", '[[ $1 == -- && $2 == mock ]]\nexec bash -ec "$3"')
        tool(tools / "v++", """
echo "$*" >> flags
if [[ $* == *--compile* ]]; then
    dest=build/flint_npu/tmp/solution/syn/report
    mkdir -p "$dest" build/flint_npu/reports/hls_reports
    echo "WARNING: [HLS] II violation due to limited memory ports"
    echo '| MacLoop | 128 | 2 |' > "$dest/multiply_csynth.rpt"
    echo 'storage details' > "$dest/binding.rpt"
    echo '<Report><SummaryOfLoopLatency><Loop_1><Name>MacLoop</Name><PipelineII>2</PipelineII>
          <Latency>130</Latency><TripCount>64</TripCount>
          </Loop_1></SummaryOfLoopLatency></Report>' > "$dest/multiply_csynth.xml"
    echo '<Report><EstimatedClockPeriod>9.4</EstimatedClockPeriod>
          <AreaEstimates><Resources><DSP>128</DSP></Resources></AreaEstimates></Report>' > "$dest/csynth.xml"
    if [[ $FAIL == compile ]]; then exit 7; fi
    echo "kernel object" > build/flint_npu.xo
    if [[ $FAIL != missing ]]; then echo 'top' > "$dest/flint_npu_csynth.rpt"; fi
    if [[ $VITIS_PROFILE != 0 ]]; then
        echo 'exported' > build/flint_npu/reports/hls_reports/flint_npu_csynth.rpt
    fi
elif [[ $FAIL == link ]]; then
    echo "failed link"
    printf 'WNS(ns) TNS(ns)\n------- -------\n -0.311 -1.858\n' > build/link/tmp/dr_timing_summary.rpt
    printf '| Intra Clock Table\n| -----\nclk_300M -0.311 -1.858 19 72974\n| Inter Clock Table\n' >> build/link/tmp/dr_timing_summary.rpt
    exit 8
else
    mkdir -p build/link/tmp/link/vivado/vpl/prj
    echo project > build/link/tmp/link/vivado/vpl/prj/prj.xpr
    echo checkpoint > build/link/tmp/test_routed.dcp
fi
""")
        tool(tools / "vivado", """
echo "$*" > vivado_args
for name in timing_summary clocks utilization utilization_hierarchical power; do
    echo "$name" > "result/reports/$name.rpt"
done
echo '| DSPs | 512 |' >> result/reports/utilization.rpt
echo 'FLINT_TIMING check=setup worst_slack_ns=0.120'
printf 'WNS(ns) TNS(ns)\n------- -------\n 0.120 0.000\n' >> result/reports/timing_summary.rpt
if [[ $FAIL == route ]]; then exit 9; fi
""")
        tool(self.job / "scripts/vitis/generate_dtbo.sh", "exit 0")
        tool(self.job / "scripts/vitis/package_firmware.sh", """
mkdir -p result/firmware
for name in flint.bit.bin flint.dtbo flint.xclbin shell.json; do
    echo test > "result/firmware/$name"
done
""")
        # macOS ships shasum instead of sha256sum.
        if not shutil.which("sha256sum"):
            tool(tools / "sha256sum", 'exec shasum -a 256 "$@"')

    def build(self, mode="0", fail=""):
        with (self.job / "build.log").open("w") as log:
            result = subprocess.run(["bash", "scripts/vitis/build.sh"], cwd=self.job,
                                    env=dict(self.env, VITIS_PROFILE=mode, FAIL=fail),
                                    stdout=log, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode == 0, not fail, (self.job / "build.log").read_text())
        self.assertEqual((self.job / "complete").exists(), not fail)
        fetched = subprocess.run(["./scripts/flint.sh", "hls-fetch"], cwd=self.root, env=self.env,
                                 text=True, capture_output=True)
        self.assertEqual(fetched.returncode == 0, not fail, fetched.stderr)
        self.assertIn("achieved_ii=2", fetched.stdout)
        reports = self.root / "build" / ("failed-reports" if fail else "reports")
        self.assertTrue((reports / "flint_npu/multiply_csynth.xml").exists())
        self.assertTrue((reports / "flint_npu/binding.rpt").exists())
        self.assertIn("port_warning_lines=1", (reports / "summary.txt").read_text())
        return reports

    def test_default(self):
        reports = self.build()
        flags = (self.job / "flags").read_text()
        self.assertNotIn("--profile", flags)
        self.assertIn("--define FLINT_MAC_CHANNELS=16", flags)
        self.assertIn("--connectivity.nk flint_npu:1", flags)
        self.assertEqual((self.job / "result/firmware/build-info").read_text(), "0 npu-v1 256 1\n")
        self.assertNotIn("--vivado.prop", flags)
        self.assertIn("test_routed.dcp", (self.job / "vivado_args").read_text())
        summary = (reports / "summary.txt").read_text()
        self.assertIn("cus=1 sram_kib=256", summary)
        self.assertIn("mac_channels=16", summary)
        self.assertIn("FLINT_WARN stage=hls-build loop=MacLoop achieved_ii=2 target_ii=1", summary)
        for field in ("latency_cycles=130", "estimated_period_ns=9.4", "dsp=128", "| DSPs |",
                      "worst_slack_ns=0.120", "0.120 0.000"):
            self.assertIn(field, summary)
        self.assertIn("flint.xclbin", (reports / "SHA256SUMS").read_text())
        with tarfile.open(self.root / "build/firmware.tar.gz") as archive:
            self.assertEqual({Path(f.name).name for f in archive if not f.isdir()},
                             {"flint.bit.bin", "flint.dtbo", "flint.xclbin", "shell.json",
                              "build-info", "SHA256SUMS"})

    def test_counters(self):
        reports = self.build("counters")
        flags = (self.job / "flags").read_text()
        self.assertIn("--profile.data flint_npu:flint_npu_1:", flags)
        self.assertNotIn("flint_npu_2", flags)
        self.assertEqual(len(list(reports.rglob("flint_npu_csynth.rpt"))), 2)

    def test_dual_cu(self):
        self.env["CUS"] = "2"
        self.build("counters")
        flags = (self.job / "flags").read_text()
        self.assertIn("--define FLINT_MAC_CHANNELS=8", flags)
        self.assertIn("--connectivity.nk flint_npu:2", flags)
        self.assertIn("--profile.data flint_npu:flint_npu_2:", flags)
        self.assertEqual((self.job / "result/firmware/build-info").read_text(), "counters npu-v1 256 2\n")

    def test_narrow_single_cu(self):
        self.env["MAC_CHANNELS"] = "8"
        self.build()
        flags = (self.job / "flags").read_text()
        self.assertIn("--define FLINT_MAC_CHANNELS=8", flags)
        self.assertIn("--connectivity.nk flint_npu:1", flags)

    def test_extra_wide_single_cu(self):
        self.env["MAC_CHANNELS"] = "32"
        self.build()
        flags = (self.job / "flags").read_text()
        self.assertIn("--define FLINT_MAC_CHANNELS=32", flags)
        self.assertIn("--connectivity.nk flint_npu:1", flags)

    def test_upload_includes_report_collector(self):
        shutil.copytree("hw/hls", self.root / "hw/hls")
        shutil.copytree("scripts/vitis", self.root / "scripts/vitis")
        tool(self.root / "bin/ssh", 'mkdir staged && tar -xzf - -C staged')
        env = dict(self.env, VITIS_SETTINGS="/settings", PLATFORM="/platform", DEVICE_TREE_REPO="/dtg")
        for cus, channels in (("1", "9"), ("2", "16"), ("2", "32")):
            rejected = subprocess.run(["./scripts/flint.sh", "hls-build"], cwd=self.root,
                                      env=dict(env, CUS=cus, MAC_CHANNELS=channels), capture_output=True)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn(b"MAC_CHANNELS", rejected.stderr)
        env["MAC_CHANNELS"] = "8"
        subprocess.run(["./scripts/flint.sh", "hls-build"], cwd=self.root, env=env, check=True)
        self.assertIn("export MAC_CHANNELS=8", (self.root / "staged/vitis.env").read_text())
        self.assertTrue((self.root / "staged/scripts/vitis/reports.py").is_file())
        self.assertTrue((self.root / "staged/hw/hls/ProgramBlock.h").is_file())
        self.assertTrue((self.root / "staged/scripts/vitis/relink.sh").is_file())

    def prepare_remote(self):
        # Run the upload and job swap in the isolated fake server. Wait for
        # the detached process so its files are ready for assertions.
        shutil.copytree("hw/hls", self.root / "hw/hls")
        shutil.copytree(self.job / "scripts/vitis", self.root / "scripts/vitis")
        tool(self.root / "bin/ssh", '''[[ $1 == -- && $2 == mock ]]
exec bash -ec "$3
wait"''')
        tool(self.root / "bin/mv", 'if [[ $1 == -T ]]; then shift; fi\nexec /bin/mv "$@"')
        platform = self.root / "board.xpfm"
        platform.touch()
        self.env.update(VITIS_SETTINGS="/dev/null", PLATFORM=str(platform), DEVICE_TREE_REPO="/tmp",
                        KV260_KERNEL_CLOCK_HZ="200000000", SRAM_KIB="256", CUS="1",
                        VITIS_PROFILE="counters", VITIS_STRATEGY="", FAIL="")

    def remote(self, action, *, reject=False, **settings):
        result = subprocess.run(["./scripts/flint.sh", action], cwd=self.root,
                                env=dict(self.env, **settings), text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, not reject, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_retry_failed_link(self):
        self.prepare_remote()
        self.remote("hls-build", FAIL="link")
        self.assertIn("-0.311 -1.858", self.remote("hls-fetch", reject=True))
        old = self.job / "result/reports"
        compile_log = (old / "compile.log").read_bytes()
        (self.job / "build/link/tmp/stale_routed.dcp").touch()
        self.remote("hls-relink")
        summary = self.remote("hls-fetch")
        self.assertIn("action=hls-relink strategy=Performance_ExplorePostRoutePhysOpt", summary)
        self.assertIn("achieved_ii=2", summary)
        self.assertIn("0.120 0.000", summary)
        self.assertNotIn("-0.311", summary)
        self.assertFalse((self.job / "build/link/tmp/stale_routed.dcp").exists())
        self.assertEqual(compile_log, (old / "compile.log").read_bytes())
        self.assertIn("prj.xpr", (self.job / "vivado_args").read_text())
        self.assertFalse((self.root / "build/.hls-pending").exists())
        flags = (self.job / "flags").read_text()
        self.assertNotIn("--compile", flags)
        for flag in ("--link", "--clock.defaultFreqHz 200000000", "--connectivity.nk flint_npu:1",
                     "--profile.data flint_npu:flint_npu_1:m_axi_gmem0:counters",
                     "--vivado.prop run.impl_1.strategy=Performance_ExplorePostRoutePhysOpt"):
            self.assertIn(flag, flags)
        self.remote("hls-relink", VITIS_STRATEGY="Performance_Explore", FAIL="link")
        self.assertIn("run.impl_1.strategy=Performance_Explore", (self.job / "flags").read_text())
        self.assertFalse((self.job / "complete").exists())
        self.assertFalse((self.job / "result/firmware").exists())
        self.assertIn("-0.311 -1.858", self.remote("hls-fetch", reject=True))
        self.assertTrue((self.root / "build/.hls-pending").exists())

    def test_reject_stale_or_incomplete_kernel(self):
        self.prepare_remote()
        self.assertIn("No compiled kernel", self.remote("hls-relink", reject=True))
        self.remote("hls-build", FAIL="compile")
        self.assertIn("No compiled kernel", self.remote("hls-relink", reject=True))
        self.remote("hls-build", VITIS_STRATEGY="Performance_ExplorePostRoutePhysOpt")
        compile_line, link_line = (self.job / "flags").read_text().splitlines()
        self.assertNotIn("--vivado.prop", compile_line)
        self.assertIn("--vivado.prop", link_line)
        self.remote("hls-fetch")
        for setting in (dict(SRAM_KIB="512"), dict(MAC_CHANNELS="8"), dict(CUS="2"),
                        dict(VITIS_PROFILE="0"), dict(PLATFORM="/other")):
            self.assertIn("settings changed", self.remote("hls-relink", reject=True, **setting))
        self.assertIn("Invalid Vivado", self.remote("hls-relink", reject=True, VITIS_STRATEGY="bad name"))
        source = self.root / "hw/hls/Npu.h"
        original = source.read_bytes()
        source.write_bytes(original + b"// modified")
        self.assertIn("sources changed", self.remote("hls-relink", reject=True))
        source.write_bytes(original)
        manifest = self.job / "build/compile.sha256"
        checksums = manifest.read_bytes()
        manifest.write_bytes(checksums.splitlines(keepends=True)[0])
        self.assertIn("manifest", self.remote("hls-relink", reject=True))
        manifest.unlink()
        self.assertIn("manifest", self.remote("hls-relink", reject=True))
        manifest.write_bytes(checksums)
        (self.job / "build/flint_npu.xo").write_text("corrupt")
        self.assertIn("inputs changed", self.remote("hls-relink", reject=True))
        self.assertTrue((self.job / "complete").is_file())
        self.assertFalse((self.root / "build/.hls-pending").exists())

    def test_failed_build(self):
        good = self.root / "build/reports"
        good.mkdir(parents=True)
        (good / "summary.txt").write_text("last good build")
        for stage in ("compile", "missing", "link", "route"):
            with self.subTest(stage=stage):
                shutil.rmtree(self.job / "build", ignore_errors=True)
                shutil.rmtree(self.job / "result", ignore_errors=True)
                reports = self.build(fail=stage)
                self.assertTrue((reports / "build.log").is_file())
                self.assertTrue((self.root / "build/.hls-pending").exists())
                self.assertFalse((self.root / "build/firmware.tar.gz").exists())
                self.assertEqual((good / "summary.txt").read_text(), "last good build")
                if stage == "route":
                    self.assertIn("| DSPs |", (reports / "summary.txt").read_text())
                if stage == "link":
                    self.assertIn("-0.311 -1.858", (reports / "summary.txt").read_text())
                    self.assertIn("clock=clk_300M worst_slack_ns=-0.311 total_slack_ns=-1.858 failing_endpoints=19",
                                  (reports / "summary.txt").read_text())
