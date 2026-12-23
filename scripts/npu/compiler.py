"""I/O adapter for the native MLIR compiler and the independent simulator."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .isa import Program

COMPILER = Path(__file__).resolve().parents[2] / "build" / "flint-compile"


@dataclass(frozen=True)
class Graph:
    image: str
    shape: tuple
    outputs: tuple
    bytecode: bytes
    dense_outputs: tuple
    projections: bytes


@dataclass(frozen=True)
class Compilation:
    data: bytes
    program: Program
    allocations: dict
    origins: list
    tiled: list
    aliases: dict
    useful_macs: int


def invoke(source, directory, options, data=None):
    if not COMPILER.exists():
        raise ValueError("run make compiler before compiling an accelerator program")
    result = subprocess.run([COMPILER, source, "--out", directory, *options],
                            input=data, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or
                         f"flint-compile exited with status {result.returncode}")
    return json.loads(result.stdout)


def import_model(model, arm_heads=False):
    """Reuse one logical MLIR module across all schedules in a sweep."""
    with TemporaryDirectory() as folder:
        options = ["--import-only"]
        if arm_heads:
            options.append("--arm-heads")
        meta = invoke("-", folder, options, model.SerializeToString())
        return Graph(meta["image"], tuple(meta["shape"]), tuple(meta["outputs"]),
                     (Path(folder) / "graph.mlirbc").read_bytes(),
                     tuple(meta.get("dense_outputs", meta["outputs"])),
                     (Path(folder) / "projections.bin").read_bytes() if arm_heads else b"")


def compile_graph(graph, kib, rows=0, order="graph", alias=True, policy="first", pin=0, emit_dir=None,
                  tile_mask=None):
    args = ["--kib", str(kib), "--rows", str(rows), "--order", order, "--policy", policy,
            "--pin", str(pin)]
    if not alias:
        args.append("--copy")
    if tile_mask is not None:
        args.extend(["--tile-mask", str(tile_mask)])
    if emit_dir is not None:
        args.append("--emit-mlir")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "graph.mlirbc"
        path.write_bytes(graph.bytecode)
        meta = invoke(path, folder, args)
        data = (path.parent / "program.flint").read_bytes()
        if emit_dir is not None:
            emit_dir.mkdir(parents=True, exist_ok=True)
            for name in ("flint.mlir", "flint_isa.mlir"):
                (emit_dir / name).write_bytes((path.parent / name).read_bytes())
    return Compilation(data, Program.decode(data), meta["allocations"], meta["origins"],
                       meta["tiled"], meta["aliases"], meta["useful_macs"])
