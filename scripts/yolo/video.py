"""Build a single offline replay from two independently timed passes."""
from html import escape
import json
from math import isclose, isfinite
from pathlib import Path
from string import Template
import sys

from PIL import Image

from .report import annotate, records


def timeline(log, count, period):
    meta, = records(log, "VIDEO")
    verify, = records(log, "VERIFY")
    streams = records(log, "STREAM")
    frames = records(log, "FRAME")
    if (meta["engine"] not in ("simulation", "fpga") or count < 2 or period <= 0 or
            verify != dict(stage="video", status="pass", frames=str(count), sources=str(count)) or
            len(frames) != 2 * count or len(streams) != 2 or records(log, "DROP")):
        raise ValueError("incomplete or unverified replay")

    tracks = []
    for index, mode in enumerate(("cpu", "ordered")):
        ready = []
        for i, row in enumerate(frames[index * count:(index + 1) * count]):
            arrival, age = float(row["arrival_ms"]), float(row["age_ms"])
            if (row["mode"] != mode or int(row["id"]) != i or int(row["source"]) != i or
                    arrival != i * period or not isfinite(age) or age <= 0 or
                    (ready and arrival + age <= ready[-1])):
                raise ValueError(f"invalid {mode} frame {i}")
            ready.append(arrival + age)
        stats = streams[index]
        total, fps = float(stats["total_ms"]), float(stats["fps"])
        if (stats["mode"] != mode or int(stats["period_ms"]) != period or
                int(stats["delivered"]) != count or int(stats["dropped"]) or
                not isfinite(total) or total <= 0 or total < ready[-1] - .001 or
                not isclose(fps, 1000 * count / total, abs_tol=.001)):
            raise ValueError(f"inconsistent {mode} summary")
        tracks.append(ready)
    return meta["engine"], tracks


def render(source, directory, period):
    log = (directory / "run.log").read_text()
    count = len(list(source.glob("*.ppm")))
    engine, tracks = timeline(log, count, period)
    prefix, *groups = log.split("FLINT_DETECTIONS count=")
    if len(groups) != count or records(prefix, "DETECTION"):
        raise ValueError("incomplete video detections")
    slides = []
    for i, group in enumerate(groups):
        size, _, rows = group.partition("\n")
        boxes = records(rows, "DETECTION")
        if int(size) != len(boxes):
            raise ValueError(f"inconsistent detections at frame {i}")
        with Image.open(source / f"{i}.ppm") as image:
            slides.append(annotate(image, boxes, "jpeg"))
    schedule = json.loads((directory / "plan.json").read_text())["schedule"]
    shape = escape(schedule["shape"].replace("x", " × "))
    if schedule["arm_heads"]:
        shape += " · Arm heads"
    board = engine == "fpga"
    page = Template(Path(__file__).with_name("video.html").read_text()).substitute(
        target="KV260" if board else "Local simulation", shape=shape,
        second="FPGA pipeline" if board else "FPGA simulation",
        note="Includes XRT synchronization." if board else "Both paths ran on the local CPU.",
        screens="".join(slides), count=count, period=period, tracks=json.dumps(tracks),
        rate=f"{1000 / period:g}")
    (directory / "video.html").write_text(page)


if __name__ == "__main__":
    try:
        render(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=video-report {exc}") from exc
