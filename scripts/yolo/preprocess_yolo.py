#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def geometry(w, h):
    scale = min(640 / w, 640 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return nw, nh, (640 - nw) // 2, (640 - nh) // 2, scale


def letterbox(image):
    nw, nh, left, top, _ = geometry(*image.size)
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(resized, (left, top))
    return (np.asarray(canvas, dtype=np.float32) / 255).transpose(2, 0, 1)[None]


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ppm", action="store_true", help="pass original RGB pixels to the Arm runner")
    mode.add_argument("--frames", type=int, metavar="LIMIT", help="stage a numbered RGB sequence")
    args = parser.parse_args()
    if args.frames is not None:
        print(frames(args.image, args.output, args.frames))
        return
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    if args.ppm:
        image.save(args.output, format="PPM")
        return
    letterbox(image).tofile(args.output)
    w, h = image.size
    nw, nh, left, top, scale = geometry(w, h)
    print(f"FLINT_INPUT original={w}x{h} resized={nw}x{nh} pad_left={left} pad_top={top} scale={scale:.9g}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=preprocess {exc}") from exc
