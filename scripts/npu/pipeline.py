"""Count convolution work per stage and time the same INT8 graph on the local CPU."""
from collections import Counter
import platform
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

from .isa import Op, SRAM
from .lower import lower
from .reference import Reference
from .schedule import schedule


def batches(cmd, stripe):
    """Yield words per output channel and fresh input words for up to four stripes."""
    rows = 1 if cmd.k == 1 else cmd.oh
    row_words = cmd.oh * cmd.ow // (4 * rows)
    loaded = 0
    for y in range(rows):
        end = min(cmd.h, y * cmd.stride - cmd.top + cmd.k)
        for x in range(0, row_words, 4 * stripe):
            words = min(4 * stripe, row_words - x)
            loads = cmd.c * words if cmd.k == 1 else (end - loaded) * cmd.c * cmd.w // 4
            yield words, loads
            loaded = end


def work(commands, channels):
    """Best-case issue cycles at II=1, with perfect overlap inside each batch."""
    counts = Counter()
    for cmd in commands:
        if cmd.op != Op.CONV:
            continue
        depth = cmd.c * cmd.k * cmd.k // 4
        for start in range(0, cmd.m, cmd.block_channels):
            active = min(cmd.block_channels, cmd.m - start)
            groups = (active + channels - 1) // channels
            stripe = 16 if active <= 64 else 8 if active <= 128 else 4
            for words, loads in batches(cmd, stripe):
                full, tail = divmod(words, stripe)
                stripes = full + bool(tail)
                bubbles = depth * max(0, 4 - tail * groups) if tail else 0
                windows = words * depth
                issues = windows * groups
                stores = words * active
                # The first pointwise stripe streams through. Later stripes
                # in the same DDR run need a separate pass over the line store.
                prepare = loads + (windows if cmd.k != 1 else 0)
                if cmd.k == 1 and not cmd.a & SRAM:
                    step = 64 if cmd.c <= 128 else 32 if cmd.c <= 256 else 16
                    runs = range(0, words, step)
                    direct = sum(min(stripe, words - x) for x in runs)
                    prepare += (words - direct) * depth
                    counts.update(point_reads=len(runs) * cmd.c, point_words=loads)
                drain = stores + words * groups
                counts["sram_commits" if cmd.dst & SRAM else "ddr_commits"] += stores
                counts.update(loads=loads, windows=windows, prepare=prepare, issues=issues,
                              bubbles=bubbles, drain=drain, stores=stores, stripes=stripes,
                              old_starts=stripes * depth, macs=windows * active * 16,
                              batches=1, floor=max(prepare, issues + bubbles, drain) + stores)
    return counts


def cpu(model, graph, image, heads):
    # Match the accelerator boundary. Exclude image quantization and decoding.
    extracted = onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model))
    core = extracted.extract_model([graph.image], list(graph.outputs))
    feeds = {graph.image: image[None]}
    for threads in (1, 0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(core.SerializeToString(), options, providers=["CPUExecutionProvider"])
        for _ in range(5):
            actual = session.run(None, feeds)
        for value, expected in zip(actual, heads):
            np.testing.assert_array_equal(value[0], expected)
        times = []
        for _ in range(50):
            start = perf_counter_ns()
            session.run(None, feeds)
            times.append((perf_counter_ns() - start) / 1e6)
        print(f"FLINT_CPU os={platform.system()} arch={platform.machine()} ort={ort.__version__} "
              f"threads={threads or 'default'} warmup=5 runs=50 p50_ms={np.median(times):.3f} "
              f"p95_ms={np.percentile(times, 95):.3f}")


def main():
    model = onnx.load("models/yolov5n-int8.onnx")
    graph = lower(model)
    programs = {rows: schedule(graph, 256 * 1024, rows).program for rows in (0, 32, 64)}
    for rows, program in programs.items():
        for width in (8, 16, 32):
            c = work(program.commands, width)
            fill = c["macs"] / (c["issues"] * width * 16)
            fields = " ".join(f"{k}={v}" for k, v in c.items())
            print(f"FLINT_PIPELINE rows={rows} channels={width} lane_fill_pct={100*fill:.3f} "
                  f"{fields} ideal_conv_ms_at_200mhz={c['floor']/200000:.3f}")
    source = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
    image, heads, _ = Reference(model, graph).check(programs[0].encode(), source)
    cpu(model, graph, image, heads)


if __name__ == "__main__":
    main()
