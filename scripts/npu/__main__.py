"""Compile, inspect, replay or sweep FLINT programs."""
import argparse
import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path
from shlex import quote

import numpy as np

from .compiler import compile_graph, import_model
from .isa import Program, SRAM
from .machine import measure, run, traffic
from ..yolo.preprocess_yolo import load_input
from ..yolo.reshape import SIZES, reshape


def listing(program, origins=None):
    for pc, cmd in enumerate(program.commands):
        origin = f"  # {origins[pc]}" if origins else ""
        yield f"{pc:04d} {cmd}{origin}"


def summary(plan):
    p = plan.program
    counts = measure(p)
    peak = max((buf.end for cmd in p.commands for buf in (*cmd.inputs, cmd.output)
                if buf.addr & SRAM), default=0)
    return dict(activation_watermark=peak, pinned=p.resident, pinned_read=counts["pinned_read"],
                ddr_arena=p.ddr, pairs=len(plan.tiled),
                tiles=sum(n for _, n in plan.tiled), commands=len(p.commands),
                macs=counts["macs"], extra_macs=counts["macs"] - plan.useful_macs,
                useful_mac_per_byte=round(plan.useful_macs / counts["ddr_total"], 3),
                ddr_read=counts["ddr_read"], ddr_write=counts["ddr_write"], gmem1_reads=counts["gmem1_reads"],
                spill_read=counts["spill_read"], spill_write=counts["spill_write"],
                constants=counts["constants"], command_bytes=counts["command_bytes"],
                ddr_total=counts["ddr_total"], ddr_cold=counts["ddr_cold"], host_input=counts["host_input"],
                host_output=counts["host_output"], sram_read=counts["sram_read"],
                sram_write=counts["sram_write"])


def save(plan, args):
    directory = args.out
    directory.mkdir(parents=True, exist_ok=True)
    p = plan.program
    data = plan.data
    (directory / "program.flint").write_bytes(data)
    (directory / "commands.txt").write_text("\n".join(listing(p, plan.origins)) + "\n")
    schedule = {k: getattr(args, k) for k in ("order", "policy", "pin", "copy", "rows", "tile_mask", "arm_heads")}
    schedule["shape"] = f"{p.image.w}x{p.image.h}"
    report = dict(summary=summary(plan), schedule=schedule, opcodes=Counter(cmd.op.name for cmd in p.commands),
                  tiled=plan.tiled, aliases=plan.aliases,
                  allocations=plan.allocations)
    (directory / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    with (directory / "traffic.csv").open("w", newline="") as file:
        cols = ["pc", "origin", "opcode", "macs", "ddr_read", "ddr_write", "constants",
                "command_bytes", "pinned_read", "sram_read", "sram_write", "gmem1_reads"]
        writer = csv.writer(file)
        writer.writerow(cols)
        for i, cmd in enumerate(p.commands):
            counts = traffic(cmd, p.constants, p.resident)
            writer.writerow([i, plan.origins[i], cmd.op.name, *(counts[k] for k in cols[3:])])
    return data, report["summary"]


def save_outputs(folder, heads):
    folder.mkdir(parents=True, exist_ok=True)
    for i, head in enumerate(heads):
        head.tofile(folder / f"head{i}.i8")


def load_model(path, shape=None, arm_heads=False):
    import onnx
    model = onnx.load(path)
    if shape and shape != "640x640":
        reshape(model, *SIZES[shape])
    return model, import_model(model, arm_heads)


def print_plan(args, stats):
    mask = "" if args.tile_mask is None else f" tile_mask={args.tile_mask}"
    print(f"FLINT_PLAN sram_kib={args.kib} pin_kib={args.pin} order={args.order} policy={args.policy} "
          f"rows={args.rows}{mask} copy={int(args.copy)} commands={stats['commands']} "
          f"pairs={stats['pairs']} tiles={stats['tiles']}")
    print(f"FLINT_COMPUTE macs={stats['macs']} extra_macs={stats['extra_macs']} "
          f"useful_mac_per_byte={stats['useful_mac_per_byte']:.3f}")
    print(f"FLINT_MEMORY activation_peak_bytes={stats['activation_watermark']} "
          f"pinned_bytes={stats['pinned']} ddr_arena_bytes={stats['ddr_arena']}")
    print(f"FLINT_TRAFFIC ddr_bytes={stats['ddr_total']} ddr_cold_bytes={stats['ddr_cold']} "
          f"host_input_bytes={stats['host_input']} host_output_bytes={stats['host_output']} "
          f"gmem1_reads={stats['gmem1_reads']}")
    print(f"FLINT_DDR activation_read_bytes={stats['ddr_read']} activation_write_bytes={stats['ddr_write']} "
          f"constant_bytes={stats['constants']} command_bytes={stats['command_bytes']}")
    print(f"FLINT_SPILL read_bytes={stats['spill_read']} write_bytes={stats['spill_write']}")
    print(f"FLINT_SRAM read_bytes={stats['sram_read']} write_bytes={stats['sram_write']} "
          f"pinned_read_bytes={stats['pinned_read']}")


def compile_program(args):
    from .reference import Reference
    model, graph = load_model(args.model, args.shape, args.arm_heads)
    plan = compile_graph(graph, args.kib, args.rows, args.order, not args.copy, args.policy,
                         pin=args.pin, emit_dir=args.out if args.emit_mlir else None, tile_mask=args.tile_mask)
    data, stats = save(plan, args)
    print_plan(args, stats)
    if args.host:
        from .host import export
        export(model, graph, args.out)
    if args.verify:
        shape = (1, *graph.shape)
        image = load_input(args.verify, shape)
        ref = Reference(model, graph)
        x, heads, decoded = ref.check(data, image)
        x.tofile(args.out / "image.i8")
        save_outputs(args.out, heads)
        decoded.tofile(args.out / "output.bin")
        print(f"FLINT_VERIFY stage=simulate status=pass heads={len(heads)} decoded_values={decoded.size}")
    print(f"FLINT_OUTPUT stage=compile path={quote(str(args.out))}")


def sweep(args):
    from .reference import Reference
    model, graph = load_model(args.model, args.shape, args.arm_heads)
    if args.verify:
        ref = Reference(model, graph)
        image = load_input(args.verify, (1, *graph.shape))
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for kib in args.sizes:
        variants = []
        for order, policy, rows, pin in product(("graph", "chain"), ("first", "reuse"), args.tiles, args.pins):
            if pin > kib:
                continue
            plan = compile_graph(graph, kib, rows, order, not args.copy, policy, pin=pin)
            if args.verify:
                ref.check(plan.data, image)
            row = dict(kib=kib, pin=pin, order=order, policy=policy, rows=rows, **summary(plan))
            results.append(row)
            variants.append(row)
        best = min(variants, key=lambda r: (r["ddr_total"], r["macs"], r["commands"]))
        whole = min(r["ddr_total"] for r in variants if not r["rows"])
        print(f"FLINT_SWEEP sram_kib={kib} pin_kib={best['pin']} order={best['order']} "
              f"policy={best['policy']} rows={best['rows']} copy={int(args.copy)} "
              f"tiles={best['tiles']} macs={best['macs']} "
              f"ddr_bytes={best['ddr_total']} whole_ddr_bytes={whole} "
              f"useful_mac_per_byte={best['useful_mac_per_byte']:.3f}", flush=True)
    with (args.out / "sweep.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"FLINT_OUTPUT stage=sweep schedules={len(results)} path={quote(str(args.out / 'sweep.csv'))}")
    if args.verify:
        print(f"FLINT_VERIFY stage=sweep status=pass schedules={len(results)}")


def replay(args):
    data = args.program.read_bytes()
    shape = Program.decode(data).image.shape
    heads = run(data, np.fromfile(args.image, np.int8).reshape(shape))
    save_outputs(args.out, heads)
    print(f"FLINT_OUTPUT stage=replay heads={len(heads)} path={quote(str(args.out))}")


def inspect(args):
    print(*listing(Program.decode(args.program.read_bytes())), sep="\n")


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def main():
    cli = argparse.ArgumentParser(prog="python -m scripts.npu", description=__doc__)
    sub = cli.add_subparsers(required=True, dest="stage")
    build = sub.add_parser("compile", help="lower the INT8 graph to a program")
    build.add_argument("--kib", type=nonnegative, default=256, help="shared SRAM per worker in KiB")
    build.add_argument("--pin", type=nonnegative, default=0, help="KiB reserved for convolution constants")
    build.add_argument("--rows", type=nonnegative, default=0, help="maximum tile height, default untiled")
    build.add_argument("--tile-mask", type=nonnegative, help="select pairs with --rows N, bit 0 for the first")
    build.add_argument("--order", choices=["graph", "chain"], default="graph")
    build.add_argument("--policy", choices=["first", "reuse"], default="first")
    build.add_argument("--emit-mlir", action="store_true", help="write logical and ISA MLIR modules")
    build.add_argument("--host", action="store_true",
                       help="export the input quantizer, output decoder and probe reference")
    build.set_defaults(action=compile_program)

    explore = sub.add_parser("sweep", help="compare schedules by logical external traffic")
    explore.add_argument("--sizes", type=nonnegative, nargs="+", default=[0, 64, 128, 256, 512, 1024, 2048, 4096])
    explore.add_argument("--tiles", type=nonnegative, nargs="+", default=[0, 4, 8, 16, 32, 64])
    explore.add_argument("--pins", type=nonnegative, nargs="+", default=[0], help="constant budgets in KiB")
    explore.set_defaults(action=sweep)
    for cmd in (build, explore):
        cmd.add_argument("--arm-heads", action="store_true", help="evaluate YOLO projections on the Arm CPU")
        cmd.add_argument("--verify", type=Path, metavar="IMAGE_OR_FLOAT_INPUT", help="compare with the original model")
        cmd.add_argument("--shape", choices=SIZES,
                         help="specialize the bundled detector to WIDTHxHEIGHT (default 640x640)")
        cmd.add_argument("--model", type=Path, default=Path("models/yolov5n-int8.onnx"))
        cmd.add_argument("--copy", action="store_true", help="copy channel joins instead of aliasing slices")
        cmd.add_argument("--out", type=Path, default=Path("build/npu"))

    execute = sub.add_parser("run", help="replay a binary program with an INT8 input")
    execute.add_argument("program", type=Path)
    execute.add_argument("image", type=Path)
    execute.add_argument("--out", type=Path, default=Path("build/npu/replay"))
    execute.set_defaults(action=replay)
    dump = sub.add_parser("disasm", help="list binary instructions")
    dump.add_argument("program", type=Path)
    dump.set_defaults(action=inspect)

    args = cli.parse_args()
    if args.action == compile_program and args.pin > args.kib:
        cli.error("weight reservation exceeds the SRAM budget")
    if args.action == sweep:
        for options in (args.tiles, args.pins):
            if 0 not in options:
                options.insert(0, 0)
    try:
        args.action(args)
    except (OSError, ValueError, AssertionError) as exc:
        raise SystemExit(f"FLINT_ERROR stage={args.stage} {exc}") from exc


if __name__ == "__main__":
    main()
