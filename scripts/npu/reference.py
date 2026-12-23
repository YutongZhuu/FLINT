"""Host-side validation only. No intermediate reference data enters the simulator."""
from copy import deepcopy

import numpy as np
import onnx
import onnxruntime as ort

from .machine import run


def session(model):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])


class Reference:
    def __init__(self, model, graph):
        model = onnx.shape_inference.infer_shapes(model)
        self.input, = [v.name for v in model.graph.input]
        self.outputs = graph.outputs
        outputs = [v.name for v in model.graph.output]
        self.original = session(model)
        self.decode = session(onnx.utils.Extractor(model).extract_model(list(self.outputs), outputs))
        # Tap the original model independently of the MLIR importer.
        tapped = deepcopy(model)
        info = {v.name: v for v in tapped.graph.value_info}
        del tapped.graph.output[:]
        tapped.graph.output.extend(info[x] for x in (graph.image, *self.outputs))
        self.tapped = session(tapped)

    def check(self, data, image):
        feeds = {self.input: image}
        quantized, *gold = self.tapped.run(None, feeds)
        actual = run(data, quantized[0])
        if len(actual) != len(gold):
            raise ValueError("unexpected number of detection heads")
        for name, result, expected in zip(self.outputs, actual, gold):
            np.testing.assert_array_equal(result, expected[0], err_msg=name)
        heads = dict(zip(self.outputs, (y[None] for y in actual)))
        decoded, = self.decode.run(None, heads)
        original, = self.original.run(None, feeds)
        np.testing.assert_array_equal(decoded, original, err_msg="decoded detections")
        return quantized[0], actual, decoded
