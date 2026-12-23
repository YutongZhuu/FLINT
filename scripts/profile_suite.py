"""Collect comparable KV260 runs and render a GitHub comment on the Mac."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .npu import machine
from .npu.isa import Program
from .vitis import reports as vitis_reports

BUILD = Path("build")
COMMENT = BUILD / "profile-comment.md"


def record(log, prefix):
    matches = [line for line in log.splitlines() if line.startswith(prefix + " ")]
    if len(matches) != 1:
        raise ValueError(f"expected one {prefix} record")
    return dict(field.split("=", 1) for field in shlex.split(matches[0])[1:])


def run(action, *args, **options):
    env = dict(os.environ, **{key: str(value) for key, value in options.items()})
    proc = subprocess.run(["./scripts/flint.sh", action, *args], env=env,
                          stdout=subprocess.PIPE, text=True)
    if proc.returncode:
        print(proc.stdout, file=sys.stderr)
        raise ValueError(f"{action} failed")
    if action == "health":
        return record(proc.stdout, "FLINT_FIRMWARE")
    folder = Path(record(proc.stdout, f"FLINT_OUTPUT stage={action}")["path"]).resolve()
    if folder.parent != BUILD.resolve() or not folder.name.startswith("run."):
        raise ValueError(f"unexpected {action} output path")
    if action == "probe" and record(proc.stdout, "FLINT_VERIFY stage=probe")["status"] != "pass":
        raise ValueError("probe failed")
    return folder


def details(title, lines):
    # Keep large vendor tables bounded and literal inside the comment.
    text = "\n".join(lines).replace("`", "'")
    if len(text) > 6000:
        text = text[:6000] + "\n... excerpt truncated"
    return f"<details><summary>{title}</summary>\n\n```text\n{text}\n```\n\n</details>"


def xrt_summary(folder, workers, launches, metrics, schedule):
    # Preserve the vendor's column names and units. XRT versions vary in
    # their table layouts. Never copy the file preamble or the raw trace.
    lines = []
    for name in ("summary.csv", "profile_summary.csv"):
        path = folder / "profile" / name
        if path.is_file():
            with path.open(errors="replace") as source:
                for line in source:
                    if re.search(r"flint_npu|gmem[012]|compute unit|stall|kernel data transfer|"
                                 r"cu port|transfer type|function name|api name|"
                                 r"xrt::(?:bo::(?:sync|read|write)|run::wait)", line, re.I):
                        if not re.search(r"(?:^|[ ,=\"'])[/~]|@|\\\\", line):
                            lines.append(line.strip())
    data = "\n".join(lines).lower()
    expected = [f"flint_npu_{i+1}" for i in range(workers)] + ["stall", "gmem0", "gmem1", "gmem2"]
    missing = [key for key in expected if key not in data]
    warning = f" — missing markers: {', '.join(missing)}" if missing else ""
    plan = Program.decode((folder / "program.flint").read_bytes())
    reads = machine.measure(plan)["gmem1_reads"] * launches
    label = (f"XRT · {workers} CU · {schedule} · {metrics['fps']} FPS with profiling · "
             f"{launches} expected launches and {reads:,} estimated gmem1 reads per active CU")
    return details(label + warning, lines or ["No matching XRT summary rows."])


def build_summary(digest):
    reports = BUILD / "reports"
    manifest = reports / "SHA256SUMS"
    checksums = manifest.read_text().splitlines() if manifest.is_file() else []
    if not any(row.split() == [digest, "flint.xclbin"] for row in checksums):
        return "Local synthesis reports unavailable or from a different bitstream."
    lines = list(vitis_reports.lines(reports / "summary.txt"))
    if not lines:
        lines.extend(vitis_reports.synthesis_summary(reports))
        lines.extend(vitis_reports.route_summary(reports))
    lines.sort(key=vitis_reports.report_order)
    return details("HLS and routed design", lines)


def collect():
    revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    firmware = run("health")
    mode, cus = firmware["profile"], int(firmware["cus"])

    def checked_log(folder):
        log = (folder / "run.log").read_text(errors="replace")
        if record(log, "FLINT_FIRMWARE") != firmware:
            raise ValueError("Firmware changed during profile-suite. Repeat with one image.")
        return log

    probe = run("probe")
    checked_log(probe)
    reference = (probe / "output.bin").read_bytes()
    program = (probe / "program.flint").read_bytes()
    plan = Program.decode(program)
    kib = plan.sram // 1024
    heads = sum(buf.size for buf in plan.outputs)
    baseline = json.loads((probe / "plan.json").read_text())
    settings = baseline.get("schedule")
    if not settings:
        raise ValueError("Missing schedule in plan.json. Run make build before profiling.")
    common = ["--kib", str(kib), "--order", settings["order"], "--policy", settings["policy"],
              "--pin", str(settings["pin"])]
    if settings.get("shape"):
        common.extend(["--shape", settings["shape"]])
    if settings["copy"]:
        common.append("--copy")
    arm_heads = settings.get("arm_heads", False)
    if arm_heads:
        common.append("--arm-heads")
    boundary = "Arm projection inputs" if arm_heads else "dense heads"
    saved = [*common, "--rows", str(settings["rows"])]
    if settings["tile_mask"] is not None:
        saved.extend(["--tile-mask", str(settings["tile_mask"])])
    # Compare the saved program with unmasked alternative tile limits.
    rows = settings["rows"] if baseline["tiled"] else 0
    controls = [r for r in (0, 64, 32) if r != rows][:2]

    def label(limit):
        return f"{limit}-row tiles" if limit else "Untiled"

    report = [
        "## FLINT · KV260 profile",
        f"Commit `{revision}` · {cus} CU · {firmware['sram_kib']} KiB/CU · "
        f"firmware profile `{mode}` · XCLBIN `{firmware['xclbin_sha256'][:12]}`",
        f"Baseline `{shlex.join(saved)}`",
        "Health and probe passed. All decoded outputs matched the probe.",
        f"Per frame · {plan.image.size:,} B in · {heads:,} B of {boundary} · {kib} KiB SRAM budget",
        "50 measured batches after 3 warmups. Timing ends at FPGA readback. DDR is modeled per frame.",
    ]
    table = [
        "| Run | CU | Frames | FPS | p50 ms | p95 ms | Commands | DDR MB | Useful MAC/byte |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    ]

    def measure(label, action, workers, batches, warmup, *schedule):
        print(f"FLINT_INFO stage=profile-suite action={action} workers={workers} {label}",
              file=sys.stderr, flush=True)
        frames = workers * batches
        folder = run(action, *schedule, ASYNC=workers-1, RUNS=frames, WARMUP=warmup)
        log = checked_log(folder)
        if (folder / "output.bin").read_bytes() != reference:
            raise ValueError(f"{label} output differs from the verified probe")
        current = (folder / "program.flint").read_bytes()
        if not schedule and current != program:
            raise ValueError(f"program changed during {label}")
        if [b.shape for b in Program.decode(current).outputs] != [b.shape for b in plan.outputs]:
            raise ValueError(f"FPGA output shapes changed during {label}")
        metrics = record(log, "FLINT_BENCHMARK")
        if [int(metrics[k]) for k in ("inflight", "runs", "warmup")] != [workers, frames, warmup]:
            raise ValueError(f"{label} settings changed. Check .env overrides.")
        if action == "profile":
            report.append(xrt_summary(folder, workers, 1 + warmup + batches, metrics, label))
        else:
            stats = json.loads((folder / "plan.json").read_text())["summary"]
            table.append(f"| {label} | {workers} | {frames} | {metrics['fps']} | "
                         f"{metrics['batch_p50_ms']} | {metrics['batch_p95_ms']} | "
                         f"{stats['commands']} | {stats['ddr_total']/1e6:.3f} | "
                         f"{stats['useful_mac_per_byte']:.3f} |")

    measure("Baseline", "benchmark", 1, 50, 3)
    measure(label(controls[0]), "benchmark", 1, 50, 3, *common, "--rows", str(controls[0]))
    if cus == 2:
        measure("Dual", "benchmark", 2, 50, 3)
    measure("Repeat", "benchmark", 1, 50, 3)
    report.append("\n".join(table))
    if mode == "0":
        report.append("Host-only firmware. Rebuild with `VITIS_PROFILE=counters` for device counters.")
    batches, warmup = (1, 0) if mode == "trace" else (6, 1)
    for workers in range(1, cus + 1):
        measure("Baseline", "profile", workers, batches, warmup)
    if mode in ("1", "counters"):
        # Compare program-port reads on one CU with the same firmware.
        for limit in controls:
            measure(label(limit), "profile", 1, batches, warmup, *common, "--rows", str(limit))
    report.append(build_summary(firmware["xclbin_sha256"]))
    return "\n\n".join(report) + "\n"


if __name__ == "__main__":
    try:
        comment = collect()
        COMMENT.write_text(comment)
        print(comment, end="")
        print(f"FLINT_OUTPUT stage=profile-suite path={COMMENT}", file=sys.stderr)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=profile-suite {exc}") from exc
