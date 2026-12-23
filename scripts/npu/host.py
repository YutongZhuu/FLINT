"""Host endpoints for a compiled FLNT program. The full model runs only for probe."""
import argparse
from pathlib import Path
from shlex import quote

import numpy as np
import onnx
import onnxruntime as ort

from .isa import Program
from .machine import run
from .reference import session
from ..yolo.postprocess_yolo import NAMES, report
from ..yolo.preprocess_yolo import load_input
from ..yolo.reshape import SIZES


def detector_tables(quantizer, decoder):
    """Tabulate the calibrated RGB and YOLOv5 boundaries for the Arm CPU."""
    pixels = np.arange(256, dtype=np.float32) / 255
    source, = quantizer.get_inputs()
    batch, channels, height, width = source.shape
    if (batch, channels) != (1, 3) or (width, height) not in SIZES.values():
        raise ValueError("unexpected YOLOv5 input shape")
    image = np.resize(pixels, source.shape)
    codes, = quantizer.run(None, {source.name: image})
    quantize = codes.ravel()[:256]
    if codes.dtype != np.int8 or not np.array_equal(codes, np.resize(quantize, image.shape)):
        raise ValueError("expected a per-tensor INT8 input quantizer")
    strides = (8, 16, 32)
    sizes = [(height // stride, width // stride) for stride in strides]
    heads = decoder.get_inputs()
    if [i.shape for i in heads] != [[1, 255, h, w] for h, w in sizes]:
        raise ValueError("unexpected YOLOv5 head layout")
    # The smallest grid has only 240 sites. Exercise half the codes per call.
    tables = np.empty((3, 7, 256), np.float32)
    for start in (0, 128):
        ramp = np.arange(start - 128, start, dtype=np.int8)
        feeds = {i.name: np.broadcast_to(np.resize(ramp, size), i.shape)
                 for i, size in zip(heads, sizes)}
        decoded, = decoder.run(None, feeds)
        offset = 0
        for table, (h, w) in zip(tables, sizes):
            rows = decoded[0, offset:offset + 3 * h * w].reshape(3, h * w, 85)
            table[0, start:start + 128] = rows[0, :128, 4]
            table[1:, start:start + 128] = rows[:, :128, 2:4].transpose(0, 2, 1).reshape(6, 128)
            offset += 3 * h * w
    # Reject a different grid, channel order or score transform at compile time.
    rng = np.random.default_rng(0)
    feeds = {i.name: rng.integers(-128, 128, i.shape, dtype=np.int8) for i in heads}
    decoded, = decoder.run(None, feeds)
    expected = []
    for x, (h, w), table, stride in zip(feeds.values(), sizes, tables, strides):
        idx = x.reshape(3, 85, h, w).transpose(0, 2, 3, 1).astype(np.int16) + 128
        y = table[0, idx]
        grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0) - .5
        y[..., :2] = (y[..., :2] * 2 + grid) * stride
        for anchor in range(3):
            for d in range(2):
                y[anchor, ..., 2+d] = table[1 + 2*anchor + d, idx[anchor, ..., 2+d]]
        expected.append(y.reshape(-1, 85))
    if not np.array_equal(np.concatenate(expected)[None], decoded):
        raise ValueError("unsupported YOLOv5 decoder")
    labels = "".join(quote(name) + "\n" for name in NAMES).encode()
    return b"YOL1" + quantize.tobytes() + np.asarray(tables, dtype="<f4").tobytes() + labels


def export(model, graph, directory):
    """Preserve the original quantization and detection math at each boundary."""
    inferred = onnx.shape_inference.infer_shapes(model)
    extractor = onnx.utils.Extractor(inferred)
    inputs = [v.name for v in model.graph.input]
    outputs = [v.name for v in model.graph.output]
    onnx.save(extractor.extract_model(inputs, [graph.image]), directory / "quantize.onnx")
    decoder = extractor.extract_model(list(graph.outputs), outputs)
    onnx.save(decoder, directory / "decode.onnx")
    onnx.save(model, directory / "reference.onnx")
    # Lookup tables always start at the dense head codes. The independent
    # probe decoder includes any projections moved to the Arm runner.
    if graph.projections:
        decoder = extractor.extract_model(list(graph.dense_outputs), outputs)
    tables = detector_tables(load(directory / "quantize.onnx"), session(decoder))
    (directory / "detector.bin").write_bytes(tables + graph.projections)


def load(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def prepare(bundle, work, path, probe):
    program = Program.decode((bundle / "program.flint").read_bytes())
    quantizer = load(bundle / "quantize.onnx")
    source, = quantizer.get_inputs()
    image = load_input(path, source.shape)
    image.tofile(work / "input.bin")
    frames = [image, 1 - image] if probe else [image]
    with (work / "images.i8").open("wb") as output:
        for frame in frames:
            x, = quantizer.run(None, {source.name: frame})
            if x.shape != (1, *program.image.shape) or x.dtype != np.int8:
                raise ValueError("unexpected quantizer output")
            x.tofile(output)


def finish(bundle, work, probe):
    data = (bundle / "program.flint").read_bytes()
    program = Program.decode(data)
    decoder = load(bundle / "decode.onnx")
    inputs = decoder.get_inputs()
    if [tuple(i.shape) for i in inputs] != [(1, *b.shape) for b in program.outputs]:
        raise ValueError("decoder inputs disagree with FLNT outputs")
    count = 2 if probe else 1
    size = sum(b.size for b in program.outputs)
    raw = np.fromfile(work / "heads.i8", np.int8)
    if raw.size != count * size:
        raise ValueError(f"expected {count * size} head bytes, received {raw.size}")
    if probe:
        reference = load(bundle / "reference.onnx")
        source, = reference.get_inputs()
        image = np.fromfile(work / "input.bin", np.float32).reshape(source.shape)
        frames = np.fromfile(work / "images.i8", np.int8).reshape(count, *program.image.shape)
    for i, frame in enumerate(raw.reshape(count, size)):
        offset = 0
        feeds = {}
        for desc, buf in zip(inputs, program.outputs):
            feeds[desc.name] = frame[offset:offset + buf.size].reshape(desc.shape)
            offset += buf.size
        decoded, = decoder.run(None, feeds)
        if probe:
            expected = run(data, frames[i])
            for j, (actual, gold) in enumerate(zip(feeds.values(), expected)):
                np.testing.assert_array_equal(actual[0], gold, err_msg=f"frame {i}, head {j}")
            original, = reference.run(None, {source.name: image if i == 0 else 1 - image})
            np.testing.assert_array_equal(decoded, original, err_msg=f"frame {i}, decoded")
        decoded.tofile(work / ("output.bin" if i == 0 else "inverse.bin"))
    if probe:
        print(f"FLINT_VERIFY stage=probe status=pass frames={count} heads={len(inputs)} "
              f"decoded_values={decoded.size * count}")
    return program.image.w, program.image.h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "finish"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    try:
        if args.step == "prepare":
            prepare(args.bundle, args.work, args.image, args.probe)
        else:
            size = finish(args.bundle, args.work, args.probe)
            report(args.image, args.work / "output.bin", size)
    except (OSError, ValueError, AssertionError) as exc:
        raise SystemExit(f"FLINT_ERROR stage={args.step} {exc}") from exc


if __name__ == "__main__":
    main()
