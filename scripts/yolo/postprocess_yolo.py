#!/usr/bin/env python3
import argparse
from pathlib import Path
from shlex import quote

import numpy as np
from PIL import Image

# Indexed by class ID in the bundled models' "names" metadata.
NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)


def iou(box, boxes):
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    intersection = np.maximum(0, bottom_right - top_left).prod(axis=1)
    area = (box[2:] - box[:2]).prod()
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-9)


def detections(pred, conf=0.25, nms_iou=0.45):
    """Return class IDs, scores and xyxy boxes in model coordinates after NMS."""
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite predictions")
    pred = pred.reshape(-1, 5 + len(NAMES))
    classes = pred[:, 5:].argmax(axis=1)
    scores = pred[:, 4] * pred[np.arange(len(pred)), classes + 5]
    keep = scores >= conf
    pred, classes, scores = pred[keep], classes[keep], scores[keep]
    center, half_size = pred[:, :2], pred[:, 2:4] / 2
    boxes = np.column_stack((center - half_size, center + half_size))
    selected = []
    for cls in np.unique(classes):
        ids = np.flatnonzero(classes == cls)
        # On ties keep the later anchor first, as in the Arm decoder.
        ids = ids[np.argsort(scores[ids], kind="stable")[::-1]]
        while len(ids):
            selected.append(ids[0])
            ids = ids[1:][iou(boxes[ids[0]], boxes[ids[1:]]) <= nms_iou]
    selected.sort(key=lambda i: scores[i], reverse=True)
    return classes[selected], scores[selected], boxes[selected]


def report(path, output, size=(640, 640), conf=.25, iou=.45):
    width, height = size
    count = sum(3 * (width // s) * (height // s) for s in (8, 16, 32))
    pred = np.fromfile(output, np.float32).reshape(count, 85)
    classes, scores, boxes = detections(pred, conf, iou)
    with Image.open(path) as image:
        w, h = image.size
    scale = min(width / w, height / h)
    left = (width - max(1, round(w * scale))) // 2
    top = (height - max(1, round(h * scale))) // 2
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, h)
    print(f"FLINT_DETECTIONS count={len(classes)}")
    for cls, score, box in zip(classes, scores, boxes):
        coords = ",".join(f"{v:.1f}" for v in box)
        print(f"FLINT_DETECTION class_id={cls} label={quote(NAMES[cls])} score={score:.4f} box_xyxy={coords}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()
    try:
        report(args.image, args.output, conf=args.conf, iou=args.iou)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"FLINT_ERROR stage=postprocess {exc}") from exc
