"""Calibrate YOLOv5n weight rounding and biases while keeping the INT8 scales fixed."""

import argparse
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper as tensor
from PIL import Image

from scripts.yolo.fp16_to_fp32 import convert_graph
from scripts.yolo.preprocess_yolo import letterbox


def session(model, outputs):
    subgraph = onnx.utils.Extractor(model).extract_model(["images"], outputs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(subgraph.SerializeToString(), options, providers=["CPUExecutionProvider"])


def fit(x, y, weights, bias):
    """Fit one column per output channel, given flattened input patches x and targets y."""
    # Work in accumulator units. Centering lets the bias absorb the mean error.
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    # The starting INT8 export rounded the scaled weights in FP32.
    codes = np.rint(weights.astype(np.float32)).astype(np.float64)
    gram = np.dot(x.T, x)
    # Target 75% of the original filters on the current inputs and 25% of the
    # floating model's outputs. Penalize large changes on high-energy inputs.
    penalty = np.maximum(gram.diagonal(), 1)
    gradient = np.dot(gram, codes - .75 * weights) - .25 * np.dot(x.T, y)
    gradient += penalty[:, None] * (codes - weights)
    gram[np.diag_indices_from(gram)] += penalty
    order = range(len(gram))
    for sweep in range(4):
        for j in (order if sweep % 2 == 0 else reversed(order)):
            # Each weight can only move to its other neighboring INT8 code.
            other = np.floor(weights[j]) + np.ceil(weights[j]) - codes[j]
            delta = other.clip(-127, 127) - codes[j]
            # Exact change in the penalized squared error for this coordinate.
            change = delta * (2 * gradient[j] + delta * gram[j, j]) < -1e-8
            if change.any():
                codes[j, change] += delta[change]
                gradient[:, change] += gram[:, j, None] * delta[change]
    intercept = .25 * my + .75 * (np.dot(mx, weights) + bias) - np.dot(mx, codes)
    return codes.T.astype(np.int8), np.rint(intercept).astype(np.int32)


def sample_patches(node, codes, positions):
    attrs = {a.name: tuple(a.ints) for a in node.attribute}
    pads = np.array(attrs["pads"]).reshape(2, 2).T
    padded = np.pad(codes, [(0, 0), *pads])
    view = np.lib.stride_tricks.sliding_window_view(padded, attrs["kernel_shape"], (1, 2))
    sh, sw = attrs["strides"]
    view = view[:, ::sh, ::sw]
    r, c = np.unravel_index(positions, view.shape[1:3])
    return view[:, r, c].swapaxes(0, 1).reshape(len(r), -1)


def calibrate(paths):
    fp = onnx.load("models/yolov5n.onnx")
    convert_graph(fp.graph)
    raw = {p.name: tensor.to_array(p).astype(np.float64) for p in fp.graph.initializer}
    conv = {n.output[0]: n for n in fp.graph.node if n.op_type == "Conv"}
    model = onnx.load("models/yolov5n-int8.onnx")
    graph = onnx.shape_inference.infer_shapes(model)
    params = {p.name: p for p in graph.graph.initializer}
    source = {n.output[0]: n for n in graph.graph.node}
    layers = [n for n in graph.graph.node if n.op_type == "Conv"]
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append({"images": letterbox(image.convert("RGB"))})
    reference = session(onnx.shape_inference.infer_shapes(fp), [n.output[0] for n in layers])
    rng = np.random.default_rng(260)
    positions = [[rng.choice(out.shape[2] * out.shape[3], 256, replace=False) for _ in images]
                 for out in reference.get_outputs()]
    targets = [[] for _ in layers]
    for i, feed in enumerate(images):
        for j, data in enumerate(reference.run(None, feed)):
            targets[j].append(data.reshape(data.shape[1], -1)[:, positions[j][i]].T)

    for j, node in enumerate(layers):
        # Re-evaluate the prefix with all preceding corrections applied.
        activation, _, zero = source[node.input[0]].input
        current = session(graph, [activation])
        offset = tensor.to_array(params[zero]).item()
        patches = []
        for feed, indices in zip(images, positions[j]):
            codes = current.run(None, feed)[0][0].astype(np.float64) - offset
            patches.append(sample_patches(node, codes, indices))

        w, ws, _ = source[node.input[1]].input
        b, bs, _ = source[node.input[2]].input
        step = tensor.to_array(params[bs]).item()
        _, weight_name, bias_name = conv[node.output[0]].input
        filters = raw[weight_name] / tensor.to_array(params[ws]).item()
        original = raw[bias_name]
        y = np.concatenate(targets[j]).astype(np.float64) / step
        x = np.concatenate(patches)
        weight, bias = fit(x, y, filters.reshape(len(original), -1).T, original / step)
        params[w].CopyFrom(tensor.from_array(weight.reshape(filters.shape), w))
        params[b].CopyFrom(tensor.from_array(bias, b))
    # Keep the original graph, including its type annotations.
    for p in model.graph.initializer:
        p.CopyFrom(params[p.name])
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Directory of calibration JPEGs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = sorted(args.images.glob("*.jpg"))
    if not files:
        parser.error("no .jpg images found")
    random.Random(260).shuffle(files)
    result = calibrate(files[:16])
    onnx.checker.check_model(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(result, args.output)
