#!/usr/bin/env python3
import argparse
import math
import sys
from pathlib import Path


def check_detections(reference, actual, min_iou):
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/yolo"))
    from postprocess_yolo import detections, iou

    expected, _, boxes = detections(reference)
    classes, _, candidates = detections(actual)
    print(f"FLINT_DETECTIONS expected={len(expected)} count={len(classes)}")
    if len(classes) != len(expected):
        raise SystemExit("FLINT_ERROR stage=compare post-NMS detection count mismatch")
    # Match high-confidence references first, using each candidate only once.
    available = np.ones(len(classes), dtype=bool)
    for cls, box in zip(expected, boxes):
        ids = np.flatnonzero(available & (classes == cls))
        overlaps = iou(box, candidates[ids])
        if not np.any(overlaps >= min_iou):
            raise SystemExit(f"FLINT_ERROR stage=compare no matching class {cls} detection at IoU >= {min_iou}")
        available[ids[overlaps.argmax()]] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--max-abs", type=float, help="maximum absolute element error")
    parser.add_argument("--max-rmse", type=float, help="maximum root mean square error")
    parser.add_argument("--min-detection-iou", type=float,
                        help="require matching YOLOv5n classes and boxes after NMS")
    args = parser.parse_args()
    for limit in (args.max_abs, args.max_rmse):
        if limit is not None and (not math.isfinite(limit) or limit < 0):
            parser.error("error thresholds must be finite and nonnegative")
    if args.min_detection_iou is not None and not 0 < args.min_detection_iou <= 1:
        parser.error("detection IoU must be in (0, 1]")

    for label, path in (
        ("model", args.model),
        ("input", args.input),
        ("actual output", args.actual),
    ):
        if not path.is_file():
            parser.error(f"{label} file does not exist: {path}")

    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(args.model), providers=["CPUExecutionProvider"]
    )
    model_input = session.get_inputs()[0]
    shape = tuple(int(dim) for dim in model_input.shape)
    if args.input.stat().st_size != math.prod(shape) * 4:
        parser.error("incorrect float32 input size")
    input_data = np.fromfile(args.input, dtype=np.float32).reshape(shape)
    if not np.isfinite(input_data).all():
        parser.error("nonfinite model input")
    reference = session.run(None, {model_input.name: input_data})[0]
    if args.actual.stat().st_size != reference.size * 4:
        parser.error("output size mismatch, expected one float32 per reference element")
    actual = np.fromfile(args.actual, dtype=np.float32)

    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise SystemExit("FLINT_ERROR stage=compare nonfinite actual or reference output")
    if args.reference_output:
        reference.tofile(args.reference_output)
    reference = reference.reshape(-1)
    difference = np.abs(actual.astype(np.float64) - reference)
    max_abs = difference.max()
    rmse = np.sqrt(np.mean(difference ** 2))
    worst = int(np.argmax(difference))
    output_shape = "x".join(map(str, session.get_outputs()[0].shape))
    print(f"FLINT_COMPARE output_shape={output_shape} elements={actual.size} all_finite=true "
          f"max_abs={max_abs:.9g} mean_abs={difference.mean():.9g} rmse={rmse:.9g} "
          f"exact_percent={100 * np.mean(actual == reference):.6f}")
    for tolerance in (1e-4, 1e-3, 1e-2):
        percent = 100 * np.mean(difference <= tolerance)
        print(f"FLINT_TOLERANCE max_abs={tolerance:g} within_percent={percent:.6f}")
    print(
        f"FLINT_WORST index={worst} actual={actual[worst]:.9g} "
        f"reference={reference[worst]:.9g}"
    )
    if args.max_abs is not None and max_abs > args.max_abs:
        raise SystemExit(f"FLINT_ERROR stage=compare max_abs exceeds {args.max_abs}")
    if args.max_rmse is not None and rmse > args.max_rmse:
        raise SystemExit(f"FLINT_ERROR stage=compare rmse exceeds {args.max_rmse}")
    if args.min_detection_iou is not None:
        check_detections(reference, actual, args.min_detection_iou)
    print("FLINT_VERIFY stage=compare status=pass")


if __name__ == "__main__":
    main()
