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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ppm", action="store_true", help="pass original RGB pixels to the Arm runner")
    args = parser.parse_args()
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
    except OSError as exc:
        raise SystemExit(f"FLINT_ERROR stage=preprocess {exc}") from exc
