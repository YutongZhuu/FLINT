"""Host endpoints for a compiled FLNT program. The full model runs only for probe."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from .isa import Program
from .machine import run


def export(model, graph, directory):
    """Preserve the original quantization and detection math at each boundary."""
    inferred = onnx.shape_inference.infer_shapes(model)
    extractor = onnx.utils.Extractor(inferred)
    inputs = [v.name for v in model.graph.input]
    outputs = [v.name for v in model.graph.output]
    onnx.save(extractor.extract_model(inputs, [graph.image]), directory / "quantize.onnx")
    onnx.save(extractor.extract_model(list(graph.outputs), outputs), directory / "decode.onnx")
    onnx.save(model, directory / "reference.onnx")


def load(path):
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def prepare(bundle, work, probe):
    program = Program.decode((bundle / "program.flint").read_bytes())
    quantizer = load(bundle / "quantize.onnx")
    source, = quantizer.get_inputs()
    image = np.fromfile(work / "input.bin", np.float32).reshape(source.shape)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "finish"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    try:
        (prepare if args.step == "prepare" else finish)(args.bundle, args.work, args.probe)
    except (OSError, ValueError, AssertionError) as exc:
        raise SystemExit(f"FLINT_ERROR stage={args.step} {exc}") from exc


if __name__ == "__main__":
    main()
