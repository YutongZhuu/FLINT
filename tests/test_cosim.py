"""Exercise co-simulation case selection without vendor tools."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


class TestCosim(unittest.TestCase):
    def test_individual_transactions(self):
        bench = "build/npu/cosim"

        def run(name):
            result = subprocess.run([bench, name], check=True, capture_output=True, text=True)
            return [line.split()[1].split("=")[1] for line in result.stdout.splitlines()
                    if line.startswith("FLINT_CSIM ")]

        self.assertEqual(run("full"), ["original", "spatial", "local-point", "local-spatial"])
        cases = run("diagnose")
        self.assertEqual(cases, ["copy", "minimal", "partial", "results", "codes",
                                 "local", "stem-ddr", "stem-sram", "pitched", "original"])
        for name in cases:
            self.assertEqual(run(name), [name])
        self.assertNotEqual(subprocess.run([bench, "missing"]).returncode, 0)

    @unittest.skipUnless(shutil.which("tclsh"), "Tcl interpreter unavailable")
    def test_tcl_inputs_survive_project_directory_change(self):
        with TemporaryDirectory(prefix="cosim test ") as folder:
            root = Path(folder).resolve()
            for name in ("scripts/vitis/cosim.tcl", "hw/hls/Npu.cpp", "tests/npu/cosim.cpp"):
                (root / name).parent.mkdir(parents=True)
                shutil.copy(name, root / name)
            # Stand in for Vitis changing directory before generating the CSim makefile.
            script = root / "check.tcl"
            script.write_text("""
proc open_project {path} {
    if {[file exists $path]} {error "reused project"}
    file mkdir $path
    cd $path
}
proc add_files {args} {
    set path [lindex $args [expr {[lindex $args 0] eq "-tb"}]]
    if {[file pathtype $path] ne "absolute" || ![file exists $path]} {error "lost $path"}
    puts "source=$path"
}
foreach name {set_top open_solution set_part create_clock csynth_design} {proc $name args {}}
proc csim_design {args} {puts "csim $args"}
proc cosim_design {args} {puts "cosim $args"}
source [file join [file dirname [info script]] scripts vitis cosim.tcl]
""")
            for case in ("minimal", "diagnose", "full", "copy", "pitched"):
                env = dict(os.environ, MAC_CHANNELS="16", COSIM_CASE=case, COSIM_TRACE="port")
                result = subprocess.run(["tclsh", str(script)], cwd=root, env=env, check=True,
                                        capture_output=True, text=True)
                self.assertIn(f"source={root}/hw/hls/Npu.cpp", result.stdout)
                self.assertIn(f"source={root}/tests/npu/cosim.cpp", result.stdout)
                self.assertIn(f"csim -argv {case}", result.stdout)
                self.assertIn(f"cosim -rtl verilog -trace_level port -argv {case}", result.stdout)
                self.assertEqual("-enable_dataflow_profiling" in result.stdout, case in ("diagnose", "full"))
