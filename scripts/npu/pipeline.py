"""Count convolution work per stage and time the same INT8 graph on the local CPU."""
from collections import Counter
import csv
import platform
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort

from .compiler import compile_graph, import_model
from .isa import Op, SRAM
from .reference import Reference


def batches(cmd, pitch):
    """Yield channel words, fresh input words and whether the DDR group drains."""
    rows = 1 if cmd.k == 1 else cmd.oh
    row_words = cmd.oh * cmd.ow // (4 * rows)
    packed = max(1, pitch // row_words)
    group = cmd.prefetch_rows
    loaded = 0
    for y in range(rows):
        needed = y * cmd.stride - cmd.top + cmd.k
        end = min(cmd.h, (needed + group - 1) // group * group)
        for x in range(0, row_words, pitch):
            words = min(pitch, row_words - x)
            loads = cmd.c * words if cmd.k == 1 else (end - loaded) * cmd.c * cmd.w // 4
            yield words, loads, (y + 1) % packed == 0 or y + 1 == rows
            loaded = end


def batch_cycles(words, stripe, depth, groups, active, loads, point_step):
    """Earliest completion of window generation and the pipeline, ignoring stalls."""
    # Spatial windows start after the rolling rows are filled.
    ready = 0 if point_step else loads
    mac = drained = 0
    for x in range(0, words, stripe):
        width = min(stripe, words - x)
        first, gap = ready, width
        if point_step and x % point_step == 0:
            # The first stripe streams as channel four arrives. Replayed
            # stripes and spatial gathers supply one window every cycle.
            span = min(point_step, words - x)
            first += 3 * span
            gap = 4 * span
        ready += depth * gap
        period = max(4, width * groups)
        # The final reduction waits for both its windows and the MAC.
        last = max(mac + (depth - 1) * period, first + (depth - 1) * max(gap, period))
        mac = last + period
        drained = max(drained, last) + width * (groups + active)
    return ready, max(ready, mac, drained)


def work(commands, channels):
    """Best-case issue cycles at II=1, with zero FIFO and arithmetic latency."""
    counts = Counter()
    for cmd in commands:
        if cmd.op != Op.CONV:
            continue
        depth = cmd.c * cmd.k * cmd.k // 4
        for active, stripe, step in cmd.mac_blocks():
            groups = (active + channels - 1) // channels
            point_step = (stripe if cmd.a & SRAM else step) if cmd.k == 1 else 0
            pitch = 256 if active <= 16 else 128 if active <= 32 else 4 * stripe
            for words, loads, commit in batches(cmd, pitch):
                if commit and not cmd.dst & SRAM:
                    counts["write_runs"] += active
                full, tail = divmod(words, stripe)
                stripes = full + bool(tail)
                bubbles = depth * max(0, 4 - tail * groups) if tail else 0
                windows = words * depth
                issues = windows * groups
                stores = words * active
                prepare, elapsed = batch_cycles(words, stripe, depth, groups, active, loads, point_step)
                if cmd.k == 1 and not cmd.a & SRAM:
                    counts.update(point_reads=len(range(0, words, step)) * cmd.c, point_words=loads)
                elif loads and not cmd.a & SRAM:
                    counts["spatial_reads"] += cmd.c if cmd.prefetch_rows > 1 else loads * 4 // cmd.w
                drain = stores + words * groups
                counts["sram_commits" if cmd.dst & SRAM else "ddr_commits"] += stores
                counts.update(loads=loads, windows=windows, prepare=prepare, issues=issues,
                              bubbles=bubbles, drain=drain, stores=stores, stripes=stripes,
                              macs=windows * active * 16, batches=1, floor=elapsed + stores)
    return counts


def layer_work(plan, channels):
    """Combine the tiles of each convolution under its original tensor name."""
    layers = {}
    for name, cmd in zip(plan.origins, plan.program.commands):
        if cmd.op == Op.CONV:
            layers.setdefault(name, Counter()).update(work([cmd], channels))
    return layers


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
    graph = import_model(model)
    plans = {rows: compile_graph(graph, 256, rows) for rows in (0, 32, 64)}
    with open("build/mac-layers.csv", "w", newline="") as file:
        writer = csv.writer(file)
        columns = "macs batches loads prepare issues bubbles drain stores floor".split()
        writer.writerow(["rows", "channels", "origin", *columns])
        for rows, plan in plans.items():
            for width in (8, 16, 32):
                c = Counter()
                for name, layer in layer_work(plan, width).items():
                    writer.writerow([rows, width, name, *(layer[k] for k in columns)])
                    c.update(layer)
                fill = c["macs"] / (c["issues"] * width * 16)
                fields = " ".join(f"{k}={v}" for k, v in c.items())
                print(f"FLINT_PIPELINE rows={rows} channels={width} lane_fill_pct={100*fill:.3f} "
                      f"{fields} ideal_conv_ms_at_200mhz={c['floor']/200000:.3f}")
    source = np.fromfile("build/bus-input.bin", np.float32).reshape(1, 3, 640, 640)
    image, heads, _ = Reference(model, graph).check(plans[0].data, source)
    cpu(model, graph, image, heads)


if __name__ == "__main__":
    main()
