"""Time the four baseline tile pairs on one KV260 CU with dense verification."""
import csv
import random
from pathlib import Path
from shlex import quote
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import onnx

from .npu.compiler import compile_graph, import_model
from .npu.isa import Op
from .npu.machine import measure
from .npu.reference import Reference
from .profile_suite import record, run


def dma_words(program):
    # NpuVectors.h copies pitched tiles in chunks of at most 128 words.
    # These are contiguous DMA loops. AXI can split them further.
    total = chunks = 0
    for cmd in program.commands:
        if cmd.op not in (Op.LOAD, Op.STORE):
            continue
        plane = cmd.h * cmd.w
        flat = cmd.pitch in (0, plane) and cmd.b in (0, plane)
        words = plane * (cmd.c if flat else 1) // 4
        total += cmd.c * plane // 4
        chunks += (words + 127) // 128 * (1 if flat else cmd.c)
    return round(total / chunks, 2) if chunks else 0


def prepare(folder):
    model = onnx.load("models/yolov5n-int8.onnx")
    graph = import_model(model)
    source = np.fromfile("build/bus-input.bin", np.float32).reshape(1, *graph.shape)
    image, heads, _ = Reference(model, graph).check(compile_graph(graph, 256).data, source)
    image.tofile(folder / "images.i8")
    (folder / "expected.i8").write_bytes(b"".join(h.tobytes() for h in heads))
    (folder / "plans").mkdir()
    pairs = [name for name, _ in compile_graph(graph, 256, 64).tiled]
    if len(pairs) != 4:
        raise ValueError("expected four baseline tile pairs")
    plans = {}
    for rows in (64, 8):
        for mask in range(16):
            plan = compile_graph(graph, 256, rows, tile_mask=mask)
            if [name for name, _ in plan.tiled] != [p for i, p in enumerate(pairs) if mask & (1 << i)]:
                raise ValueError("tile candidates changed between configurations")
            key = f"{rows}-{mask}"
            (folder / "plans" / f"{key}.flint").write_bytes(plan.data)
            stats = measure(plan.program)
            plans[key] = dict(rows=rows, mask=mask, commands=stats["commands"],
                              halo_macs=stats["macs"] - plan.useful_macs, parameter_bytes=stats["constants"],
                              ddr_bytes=stats["ddr_total"], gmem1_reads=stats["gmem1_reads"],
                              dma_words=dma_words(plan.program))
    # Reverse the second pass to balance linear drift across the experiment.
    order = list(plans)
    random.Random(260).shuffle(order)
    order += order[::-1]
    (folder / "order").write_text("".join(key + "\n" for key in order))
    return plans, order


def trials(log, plans, order):
    blocks = log.split("FLINT_TILE id=")[1:]
    if [block.splitlines()[0] for block in blocks] != order:
        raise ValueError("incomplete or reordered tile trials")
    settings = None
    for key, block in zip(order, blocks):
        metrics = record(block, "FLINT_BENCHMARK")
        current = int(metrics["warmup"]), int(metrics["runs"])
        if metrics["inflight"] != "1" or settings not in (None, current):
            raise ValueError("inconsistent tile benchmark settings")
        settings = current
        p50, p95 = (float(metrics[f"batch_p{p}_ms"]) for p in (50, 95))
        if not 0 < p50 <= p95 < float("inf"):
            raise ValueError("invalid tile latency")
        yield dict(**plans[key], warmup=current[0], runs=current[1], p50_ms=p50, p95_ms=p95)


def report(samples):
    # Fit one additive latency change per pair on the balanced 64-row grid.
    # Leave every 8-row measurement out of the choice.
    train = [s for s in samples if s["rows"] == 64]
    selected = 0
    for i in range(4):
        on, off = (np.mean([s["p50_ms"] for s in train if ((s["mask"] >> i) & 1) == bit])
                   for bit in (1, 0))
        if on < off:
            selected |= 1 << i
        print(f"FLINT_TILE_EFFECT bit={i} delta_ms={on - off:.3f}")
    for rows in (64, 8):
        grid = [s for s in samples if s["rows"] == rows]
        times = [[s["p50_ms"] for s in grid if s["mask"] == mask] for mask in range(16)]
        medians = np.mean(times, axis=1)
        best = int(np.argmin(medians))
        fewest = min(grid, key=lambda s: s["ddr_bytes"])["mask"]
        wins = max(times[selected]) < min(*times[0], *times[fewest])
        print(f"FLINT_TILE_RESULT rows={rows} selected={selected} mean_p50_ms={medians[selected]:.3f} "
              f"best={best} gap_ms={medians[selected]-medians[best]:.3f} untiled_ms={medians[0]:.3f} "
              f"min_bytes_mask={fewest} min_bytes_ms={medians[fewest]:.3f} "
              f"max_repeat_delta_ms={np.ptp(times, axis=1).max():.3f} beats_controls={int(wins)}")


def main():
    start = monotonic()
    with TemporaryDirectory(dir="build") as tmp:
        plans, order = prepare(Path(tmp))
        folder = run("tile-suite", str(Path(tmp).resolve()))
    log = (folder / "run.log").read_text()
    firmware = record(log, "FLINT_FIRMWARE")
    samples = list(trials(log, plans, order))
    with (folder / "tiles.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=samples[0])
        writer.writeheader()
        writer.writerows(samples)
    report(samples)
    print(f"FLINT_VERIFY stage=tile-suite status=pass trials={len(samples)} "
          f"xclbin_sha256={firmware['xclbin_sha256']} elapsed_s={monotonic()-start:.1f}")
    print(f"FLINT_OUTPUT stage=tile-suite path={quote(str(folder / 'tiles.csv'))}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as error:
        raise SystemExit(f"FLINT_ERROR stage=tile-suite {error}") from error
