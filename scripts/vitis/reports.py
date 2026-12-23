"""Collect Vitis HLS reports and summarize the synthesized and routed design."""
from collections import Counter
import filecmp
from itertools import islice
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET


def collect(source, reports):
    """v++ exports a subset of the solution's syn/report tree to hls_reports."""
    kernel = source.name
    functions = reports / kernel
    functions.mkdir(parents=True, exist_ok=True)
    for src in sorted(source.rglob("*")):
        if src.is_symlink() or not src.is_file() or not src.stat().st_size:
            continue
        synthesis = src.stem == "csynth" or src.stem.endswith("_csynth")
        report_dir = "hls_reports" in src.parts or "/syn/report/" in src.as_posix()
        if not (src.name == "vitis_hls.log" or
                (src.suffix in (".rpt", ".xml") and (synthesis or report_dir))):
            continue
        dest = reports if src.stem in ("csynth", kernel + "_csynth") else functions
        target = dest / src.name
        if target.exists():
            if filecmp.cmp(src, target, shallow=False):
                continue
            # Keep different reports with the same basename (e.g. multiple solutions).
            target = functions / src.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)


def lines(path):
    if path.is_file():
        with path.open(errors="replace") as stream:
            for row in stream:
                yield row.strip()


PIPELINE_LOOPS = ("MacLoop", "LoadWords", "LoadLocal", "FillLine", "PointLoop", "PointReplay", "WindowLoop",
                  "Receive", "RequantLoop", "StoreWords", "CommitWords")


def report_order(row):
    # Keep timing and resources visible before verbose per-loop tables.
    if not row.startswith(("FLINT_HLS loop=", "FLINT_HLS |")):
        return 0
    return next((i for i, name in enumerate(PIPELINE_LOOPS, 1) if name in row),
                len(PIPELINE_LOOPS) + 1)


def synthesis_summary(reports):
    """Show achieved loop intervals and flag pipeline bottlenecks."""
    found = set()
    for path in sorted(reports.rglob("*csynth.xml")):
        try:
            root = ET.parse(path)
        except (ET.ParseError, LookupError):
            continue  # A failed compile may leave a partial report.
        if path.parent == reports:
            clock = root.findtext(".//EstimatedClockPeriod")
            if clock:
                found.add(f"FLINT_HLS estimated_period_ns={clock}")
            area = root.find(".//AreaEstimates/Resources")
            if area is not None:
                values = [f"{k.lower()}={area.findtext(k)}" for k in
                          ("LUT", "FF", "DSP", "DSP48E", "BRAM_18K", "URAM") if area.findtext(k)]
                if values:
                    found.add("FLINT_HLS_RESOURCES " + " ".join(values))
        for loop in root.findall(".//SummaryOfLoopLatency/*"):
            name = loop.findtext("Name", "")
            interval = loop.findtext("PipelineII", "?")
            stage = any(label in name for label in PIPELINE_LOOPS)
            if re.fullmatch(r"[A-Za-z0-9_.-]+", name) and (stage or interval != "?"):
                if stage and interval.isdigit() and int(interval) > 1:
                    found.add(f"FLINT_WARN stage=hls-build loop={name} achieved_ii={interval} target_ii=1")
                found.add("FLINT_HLS loop={} achieved_ii={} latency_cycles={} trip_count={}".format(
                    name, interval, loop.findtext("Latency", "?"),
                    loop.findtext("TripCount", "?")))
    for path in sorted(reports.rglob("*csynth.rpt")):
        for row in lines(path):
            if "MacLoop" in row and "|" in row:
                found.add("FLINT_HLS " + row)
    yield from sorted(found, key=lambda row: (report_order(row), row))
    if not any("MacLoop" in row for row in found):
        yield "FLINT_WARN stage=hls-build MacLoop not found in synthesis reports"

    # Retain full diagnostics locally. Only share counts in the PR summary.
    counts = Counter()
    for row in lines(reports / "compile.log"):
        if "WARNING:" in row:
            for label, pattern in (("ii", r"II violation|initiation interval"),
                                   ("ports", r"memory ports?|limited ports?|port conflict"),
                                   ("burst", r"burst")):
                if re.search(pattern, row, re.I):
                    counts[label] += 1
    if (reports / "compile.log").exists():
        yield (f"FLINT_HLS ii_warning_lines={counts['ii']} port_warning_lines={counts['ports']} "
               f"burst_warning_lines={counts['burst']}")


def route_summary(reports):
    for row in lines(reports / "route.log"):
        if row.startswith("FLINT_TIMING "):
            yield row
    for row in lines(reports / "utilization.rpt"):
        if re.match(r"\|\s*(?:Site Type|CLB LUTs|CLB Registers|Block RAM Tile|URAM|DSPs)\b", row):
            yield "FLINT_ROUTE " + row
    timing = iter(lines(reports / "timing_summary.rpt"))
    for row in timing:
        if "WNS(ns)" in row:
            yield "FLINT_ROUTE " + row
            for values in islice(timing, 4):
                if re.match(r"^-?\d", values):
                    yield "FLINT_ROUTE " + values
                    break
            break
    # A failed link may leave only dr_timing_summary.rpt. Identify which
    # clock missed setup without copying machine paths from the report.
    for row in timing:
        if row.startswith("| Intra Clock Table"):
            break
    for row in timing:
        if row.startswith("| Inter Clock Table"):
            break
        missed = re.match(r"^([\w./-]+)\s+(-\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+)\s+\d+", row)
        if missed:
            clock, worst, total, endpoints = missed.groups()
            yield (f"FLINT_TIMING check=setup clock={clock} worst_slack_ns={worst} "
                   f"total_slack_ns={total} failing_endpoints={endpoints}")
    for row in lines(reports / "power.rpt"):
        if row.startswith("| Total On-Chip Power"):
            yield "FLINT_ROUTE " + row


def main(stage):
    reports = Path("result/reports")
    if stage == "route":
        summary = route_summary(reports)
    else:
        collect(Path("build") / stage, reports)
        summary = synthesis_summary(reports)
    with (reports / "summary.txt").open("a") as output:
        for row in summary:
            print(row)
            print(row, file=output)
    if stage != "route" and not any((reports / name).is_file()
                                    for name in (stage + "_csynth.rpt", "csynth.rpt")):
        sys.exit(f"FLINT_ERROR stage=hls-build Missing HLS synthesis report for {stage}")


if __name__ == "__main__":
    main(sys.argv[1])
