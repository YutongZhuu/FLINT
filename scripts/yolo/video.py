"""Write one annotated MP4 per timed pass with the measured frame timestamps."""
from math import isfinite
from pathlib import Path
from shlex import quote
import subprocess
import sys
from tempfile import TemporaryDirectory

from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw

from .report import detections, records


def timeline(log, count, period):
    meta, = records(log, "VIDEO")
    verify, = records(log, "VERIFY")
    streams = records(log, "STREAM")
    frames = records(log, "FRAME")
    if (meta["engine"] not in ("simulation", "fpga") or count < 2 or period <= 0 or
            verify != dict(stage="video", status="pass", frames=str(count), sources=str(count)) or
            len(frames) != 2 * count or len(streams) != 2 or records(log, "DROP")):
        raise ValueError("incomplete or unverified replay")

    tracks, rates = [], []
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
        half = .0005  # The log rounds duration and FPS independently to three decimals.
        if (stats["mode"] != mode or int(stats["period_ms"]) != period or
                int(stats["delivered"]) != count or int(stats["dropped"]) or
                not isfinite(total) or total < ready[-1] - .001 or not isfinite(fps) or fps <= 0 or
                not (total - half) * (fps - half) <= 1000 * count <= (total + half) * (fps + half)):
            raise ValueError(f"inconsistent {mode} summary")
        tracks.append(ready)
        rates.append(f"{fps:.2f}")
    return meta["engine"], tracks, rates


def encode(folder, name, times, period):
    # Hold the initial blank and then each result until its successor is ready.
    # The concat demuxer needs a repeated last image to honor its duration.
    stamps = [0, *times, times[-1] + period]
    with (folder / "frames.txt").open("w") as manifest:
        for i, (start, end) in enumerate(zip(stamps, stamps[1:])):
            manifest.write(f"file {i}.ppm\noption framerate 1000\nduration {(end-start)/1000:.6f}\n")
        manifest.write(f"file {len(times)}.ppm\noption framerate 1000\n")
    subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror",
                    "-f", "concat", "-safe", "0", "-i", "frames.txt",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    # Use a normal nominal rate for AVC level selection. Timestamps stay in ms.
                    "-c:v", "libx264", "-x264-params", "fps=30/1", "-bf", "0", "-fps_mode", "vfr",
                    "-movflags", "+faststart", name], check=True, cwd=folder)


def render(source, directory, period):
    log = (directory / "run.log").read_text()
    count = len(list(source.glob("*.ppm")))
    engine, tracks, rates = timeline(log, count, period)
    prefix, *groups = log.split("FLINT_DETECTIONS count=")
    if len(groups) != count or records(prefix, "DETECTION"):
        raise ValueError("incomplete video detections")
    names = ["cpu.mp4", f"{engine}.mp4"]
    with TemporaryDirectory(dir=directory) as tmp:
        folder = Path(tmp)
        for i, group in enumerate(groups):
            size, _, rows = group.partition("\n")
            boxes = records(rows, "DETECTION")
            if int(size) != len(boxes):
                raise ValueError(f"inconsistent detections at frame {i}")
            with Image.open(source / f"{i}.ppm") as image:
                if i == 0:
                    Image.new("RGB", image.size).save(folder / "0.ppm")
                draw = ImageDraw.Draw(image)
                for rect, color, _ in detections(boxes, image.size):
                    draw.rectangle(rect, outline=color, width=2)
                image.save(folder / f"{i+1}.ppm")
        for name, times in zip(names, tracks):
            encode(folder, name, times, period)
        for name, rate in zip(names, rates):
            path = (folder / name).replace(directory / name)
            print(f"FLINT_OUTPUT stage=video-report fps={rate} path={quote(str(path))}")


if __name__ == "__main__":
    try:
        render(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=video-report {exc}") from exc
