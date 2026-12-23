#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def geometry(w, h, size=(640, 640)):
    width, height = size
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return nw, nh, (width - nw) // 2, (height - nh) // 2, scale


def letterbox(image, size=(640, 640)):
    nw, nh, left, top, _ = geometry(*image.size, size)
    # Match the Arm runner's horizontal-first RGB rounding. Some Pillow
    # versions reverse the passes when shrinking very tall images.
    if image.width != nw:
        image = image.resize((nw, image.height), Image.Resampling.BILINEAR)
    if image.height != nh:
        image = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", size, (114, 114, 114))
    canvas.paste(image, (left, top))
    return (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)[None]


def load_input(path, shape):
    """Read a raw float tensor or letterbox an image to the chosen NCHW shape."""
    if path.suffix.lower() == ".bin":
        return np.fromfile(path, np.float32).reshape(shape)
    size = (shape[3], shape[2])
    with Image.open(path) as image:
        w, h = image.size
        nw, nh, left, top, scale = geometry(w, h, size)
        print(f"FLINT_INPUT original={w}x{h} resized={nw}x{nh} pad_left={left} pad_top={top} scale={scale:.9g}")
        return letterbox(image.convert("RGB"), size)


def frames(path, folder, limit):
    if limit < 1:
        raise ValueError("expected a positive frame limit")
    folder.mkdir()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and
                       p.suffix.lower() in (".jpg", ".jpeg", ".png", ".ppm", ".webp"))[:limit]
        if not files:
            raise ValueError("no images in the frame directory")
        for i, file in enumerate(files):
            with Image.open(file) as image:
                image.convert("RGB").save(folder / f"{i}.ppm")
        return len(files)
    # Exercise different image geometry even with just the bundled sample.
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.save(folder / "0.ppm")
    if limit > 1:
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(folder / "1.ppm")
    if limit > 2:
        image.transpose(Image.Transpose.ROTATE_90).save(folder / "2.ppm")
    return min(3, limit)


def video(path, folder, limit, period):
    from imageio_ffmpeg import get_ffmpeg_exe

    if limit < 2 or period < 1:
        raise ValueError("video needs a positive frame period and at least two frames")
    folder.mkdir()
    # Resample by presentation time and bound RGB staging on the board.
    filters = (f"setpts=PTS-STARTPTS,fps=1000/{period}:round=up,"
               "scale='min(960,iw)':'min(960,ih)':force_original_aspect_ratio=decrease")
    # Restrict input to the open clip. Single-thread decode keeps Theora pixels reproducible.
    with path.open("rb") as clip:
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                        "-protocol_whitelist", "fd", "-i", "fd:", "-an", "-vf", filters,
                        "-frames:v", str(limit), "-pix_fmt", "rgb24", "-start_number", "0",
                        str(folder / "%d.ppm")], stdin=clip, check=True)
    count = len(list(folder.glob("*.ppm")))
    if count < 2:
        raise ValueError("video yielded fewer than two frames, try a shorter PERIOD_MS")
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ppm", action="store_true", help="pass original RGB pixels to the Arm runner")
    mode.add_argument("--frames", type=int, metavar="LIMIT", help="stage a numbered RGB sequence")
    mode.add_argument("--video", type=int, nargs=2, metavar=("LIMIT", "PERIOD_MS"))
    args = parser.parse_args()
    if args.video:
        print(video(args.image, args.output, *args.video))
        return
    if args.frames is not None:
        print(frames(args.image, args.output, args.frames))
        return
    if args.ppm:
        with Image.open(args.image) as source:
            source.convert("RGB").save(args.output, format="PPM")
        return
    load_input(args.image, (1, 3, 640, 640)).tofile(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=preprocess {exc}") from exc
