"""Specialize the bundled YOLOv5n graph for a smaller letterbox."""

# The deepest grid has stride 32. A row must occupy whole four-byte words.
SIZES = {f"{w}x{h}": (w, h) for w, h in (
    (640, 640), (640, 512), (640, 384), (512, 640), (384, 640))}


def reshape(model, width, height):
    import numpy as np
    from onnx import numpy_helper as tensor

    graph = model.graph
    source, = graph.input
    result, = graph.output
    dims = source.type.tensor_type.shape.dim
    output = result.type.tensor_type.shape.dim
    if ([d.dim_value for d in dims] != [1, 3, 640, 640] or
            [d.dim_value for d in output] != [1, 25200, 85]):
        raise ValueError("expected the square YOLOv5n export")
    dims[2].dim_value, dims[3].dim_value = height, width
    del graph.value_info[:]  # Re-infer intermediate shapes on import.
    shapes, grids = {}, {}
    output[1].dim_value = 0
    for stride in (8, 16, 32):
        n, h, w = 640 // stride, height // stride, width // stride
        shapes[(1, 3, 85, n, n)] = (1, 3, 85, h, w)
        shapes[(1, 3 * n * n, 85)] = (1, 3 * h * w, 85)
        grids[(1, 3, n, n, 2)] = (h, w)
        output[1].dim_value += 3 * h * w
    cropped = 0
    for node in graph.node:
        if node.op_type != "Constant" or not node.attribute:
            continue
        value = node.attribute[0].t
        a = tensor.to_array(value)
        if a.ndim == 1 and tuple(a) in shapes:
            data = np.asarray(shapes.pop(tuple(a)), dtype=a.dtype)
        elif a.shape in grids:
            # Both the origin grid and the per-anchor box sizes are static.
            h, w = grids[a.shape]
            data = a[:, :, :h, :w]
            cropped += 1
        else:
            continue
        value.CopyFrom(tensor.from_array(data, value.name))
    if shapes or cropped != 6:
        raise ValueError("unexpected YOLOv5n grid constants")
    return model
