"""Render the runner's original-pixel detections after timing has finished."""
import base64
from html import escape
from io import BytesIO
import json
from math import isclose, isfinite
from pathlib import Path
import shlex
from string import Template
import sys

from PIL import Image

from .postprocess_yolo import NAMES

LABEL_HEIGHT = 34


def records(log, tag):
    return [dict(field.split("=", 1) for field in shlex.split(line)[1:])
            for line in log.splitlines() if line.startswith("FLINT_" + tag + " ")]


def label_position(box, canvas, width, placed):
    """Prefer a free corner, then minimize overlap with higher-scoring labels."""
    x, y, right, bottom = box
    w, h = canvas
    best = (float("inf"), 0, 0)
    for top in (y - LABEL_HEIGHT, bottom, y, bottom - LABEL_HEIGHT):
        ty = min(max(0, top), h - LABEL_HEIGHT)
        # Inset outside labels by eight pixels to keep them attached to the box.
        for left in (x, right - width, x - width + 8, right - 8):
            tx = min(max(0, left), w - width)
            worst = 0
            for px, py, size in placed:
                dx = min(tx + width, px + size) - max(tx, px)
                dy = LABEL_HEIGHT - abs(ty - py)
                if dx > 0 and dy > 0:
                    worst = max(worst, dx * dy / min(width, size))
            if not worst:
                return tx, ty
            best = min(best, (worst, tx, ty))
    return best[1:]


def detections(boxes, size):
    w, h = size
    colors = ("#48f3ce", "#ffc85a", "#99bfff", "#ff9eb4")
    for box in boxes:
        cls, score = int(box["class_id"]), float(box["score"])
        x, y, right, bottom = map(float, box["box_xyxy"].split(","))
        if not (0 <= cls < len(NAMES) and 0 <= score <= 1 and
                0 <= x <= right <= w and 0 <= y <= bottom <= h):
            raise ValueError("invalid detection")
        yield (x, y, right, bottom), colors[cls % len(colors)], f"{NAMES[cls]} {score:.0%}"


def annotate(image, boxes):
    w, h = image.size
    data = BytesIO()
    image.save(data, format="PNG")
    pixels = base64.b64encode(data.getvalue()).decode()
    scale = min(w / 810, h / 480)
    if len(boxes) > 6:
        scale *= .8
    marks = []
    tags = []
    placed = []
    for (x, y, right, bottom), color, label in detections(boxes, image.size):
        marks.append(f'<rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}" '
                     f'fill="none" stroke="{color}" stroke-width="{4*scale}"/>')
        width = 14 * len(label) + 18
        bounds = (x / scale, y / scale, right / scale, bottom / scale)
        tx, ty = label_position(bounds, (w / scale, h / scale), width, placed)
        placed.append((tx, ty, width))
        tags.append(f'<g transform="translate({tx} {ty})"><rect width="{width}" height="{LABEL_HEIGHT}" '
                    f'rx="4" fill="{color}"/><text x="9" y="24">{escape(label)}</text></g>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img">'
            f'<title>{len(boxes)} detections on the original RGB image</title>'
            f'<image width="{w}" height="{h}" href="data:image/png;base64,{pixels}"/>'
            f'<g>{"".join(marks)}<g transform="scale({scale})" font-family="monospace" '
            f'font-size="22" font-weight="bold" fill="#071e25">{"".join(tags)}</g></g></svg>')


def comparison(log, schedule, svg, count, size):
    cpu, other = records(log, "COMPARE")
    verify, = records(log, "VERIFY")
    runs, warmup = int(cpu["runs"]), int(cpu["warmup"])
    board = other["engine"] == "fpga"
    if (cpu["engine"] != "cpu" or other["engine"] not in ("fpga", "simulation") or
            runs < 1 or warmup < 0 or runs != int(other["runs"]) or warmup != int(other["warmup"]) or
            verify != dict(stage="compare", status="pass", pairs=str(runs + warmup))):
        raise ValueError("incomplete or unverified comparison")
    fields = ("prepare_ms", "inference_ms", "post_ms", "frame_ms", "fps")
    a, b = ([float(row[key]) for key in fields] for row in (cpu, other))
    for row in (a, b):
        if (not all(isfinite(n) and n > 0 for n in row) or
                not isclose(sum(row[:3]), row[3], abs_tol=.000003) or
                not isclose(1000 / row[3], row[4], abs_tol=.00001)):
            raise ValueError("invalid timing")
    peak = max(a[3], b[3])
    title = "FPGA" if board else "Simulation"
    bars = "".join(
        f'<div class="meter"><b>{name}</b><strong>{row[3]:,.2f} ms</strong>'
        f'<span>{row[4]:.2f} FPS</span><div><i style="width:{row[3]/peak:.4%}"></i></div></div>'
        for name, row in (("CPU only", a), (title, b)))
    rows = "".join(f'<tr><th>{name}</th><td>{left:,.3f}</td><td>{right:,.3f}</td></tr>'
                   for name, left, right in zip(("RGB preparation", "Inference", "Decode + NMS"), a, b))
    if board:
        speedup, = records(log, "SPEEDUP")
        if speedup["scope"] != "rgb_to_boxes" or not isclose(float(speedup["ratio"]), a[3] / b[3], abs_tol=.0001):
            raise ValueError("inconsistent frame-time ratio")
        description = f'<b>{a[3]/b[3]:.2f}×</b> CPU time divided by accelerated time, including XRT sync.'
    else:
        description = "Both paths ran on the local CPU. Hardware speedup requires a KV260 run."
    model = escape(schedule["shape"].replace("x", " × "))
    if schedule["arm_heads"]:
        model += " &nbsp;·&nbsp; Arm heads"
    verified = f"{count} matching detection{'s' if count != 1 else ''}" if count else "No detections on either path"
    return Template(Path(__file__).with_name("comparison.html").read_text()).substitute(
        target="KV260" if board else "Local preview", model=model, title=title, image=svg,
        verified=verified, layout="wide" if size[0] > size[1] else "portrait",
        runs=runs, warmup=warmup, bars=bars, rows=rows, description=description)


def render(source, directory, mode):
    log = (directory / "run.log").read_text()
    summary, = records(log, "DETECTIONS")
    boxes = records(log, "DETECTION")
    if int(summary["count"]) != len(boxes):
        raise ValueError("incomplete detections")
    with Image.open(source) as image:
        svg = annotate(image, boxes)
    if mode == "compare":
        schedule = json.loads((directory / "plan.json").read_text())["schedule"]
        (directory / "comparison.html").write_text(comparison(log, schedule, svg, len(boxes), image.size))
    (directory / "detections.svg").write_text(svg)


if __name__ == "__main__":
    try:
        render(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=report {exc}") from exc
