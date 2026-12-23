"""FLINT v1 single-frame command stream. See docs/simulator.md."""
from dataclasses import dataclass
from enum import IntEnum
from struct import Struct

SRAM = 1 << 31
HEADER = Struct("<4s7I")
BUFFER = Struct("<4I")
COMMAND = Struct("<16I")
CONV_PARAMS = Struct("<iiiIf")  # x zero, w zero, y zero, SiLU flag, multiplier
ADD_PARAMS = Struct("<iI256i")  # signed multiplier, right shift, per-code bias
MAGIC = b"FLNT"
VERSION = 1
# FLNT limits shared with hw/hls/Npu.h, independent of the configured SRAM.
MAX_OUTPUTS = 16
MAX_WIDTH = 1024
LINE_DEPTH = 1024


class Op(IntEnum):
    LOAD = 1
    STORE = 2
    COPY = 3
    CONV = 4
    MAP = 5
    ADD = 6
    MAXPOOL = 7
    RESIZE = 8


@dataclass(frozen=True)
class Buffer:
    addr: int
    c: int
    h: int
    w: int
    pitch: int = 0  # optional channel stride in bytes

    @property
    def size(self):
        return self.c * self.h * self.w

    @property
    def shape(self):
        return self.c, self.h, self.w

    @property
    def plane(self):
        return self.pitch or self.h * self.w

    @property
    def offset(self):
        return self.addr & (SRAM - 1)

    @property
    def end(self):
        return self.offset + (self.c - 1) * self.plane + self.h * self.w

    def check(self, sram, ddr):
        limit = sram if self.addr & SRAM else ddr
        if (min(self.shape) <= 0 or max(self.shape) > 65535 or self.plane < self.h * self.w or
                self.end > limit or self.offset % 4 or self.plane % 4 or self.h * self.w % 4):
            raise ValueError(f"invalid or out-of-range buffer {self}")

    def overlaps(self, other):
        # Conservative for strided copies. The compiler never interleaves
        # the storage of a source and destination of the same instruction.
        return (not ((self.addr ^ other.addr) & SRAM) and
                self.offset < other.end and other.offset < self.end)

    def __str__(self):
        location = "S" if self.addr & SRAM else "D"
        pitch = f"/{self.pitch}" if self.pitch else ""
        return f"{location}+{self.offset:#x}[{self.c}x{self.h}x{self.w}{pitch}]"


@dataclass(frozen=True)
class Command:
    op: Op
    a: int
    dst: int
    c: int
    h: int
    w: int
    b: int = 0  # ADD input B, or destination channel pitch for STORE/COPY
    m: int = 0
    oh: int = 0
    ow: int = 0
    k: int = 0
    stride: int = 0
    left: int = 0
    top: int = 0
    params: int = 0
    pitch: int = 0  # source channel pitch for LOAD/COPY

    @property
    def inputs(self):
        x = Buffer(self.a, self.c, self.h, self.w, self.pitch)
        if self.op == Op.ADD:
            return x, Buffer(self.b, self.c, self.h, self.w)
        return (x,)

    @property
    def output(self):
        if self.op == Op.CONV:
            return Buffer(self.dst, self.m, self.oh, self.ow)
        if self.op == Op.RESIZE:
            return Buffer(self.dst, self.c, 2 * self.h, 2 * self.w)
        return Buffer(self.dst, self.c, self.h, self.w, self.b if self.op in (Op.STORE, Op.COPY) else 0)

    @property
    def weights(self):
        return self.c * self.m * self.k * self.k

    @property
    def prefetch_rows(self):
        pitch = (self.w + 7) // 8
        return 3 if self.k == 3 and not self.a & SRAM and 6 * (self.c // 4) * pitch <= LINE_DEPTH else 1

    @property
    def block_channels(self):
        depth = self.c * self.k * self.k // 4
        return 256 if depth <= 128 else 128 if depth <= 256 else 64

    def mac_blocks(self):
        """Active filters, words per stripe and pointwise DDR words per run."""
        span = 64 if self.c <= 128 else 32 if self.c <= 256 else 16
        for start in range(0, self.m, self.block_channels):
            active = min(self.block_channels, self.m - start)
            stripe = 16 if active <= 64 else 8 if active <= 128 else 4
            yield active, stripe, min(span, 4 * stripe)

    @property
    def passes(self):
        # The MAC reads its input once per block of output channels.
        if self.op != Op.CONV:
            return 1
        block = self.block_channels
        return (self.m + block - 1) // block

    def constant_bytes(self, constants):
        if self.op == Op.CONV:
            if self.params + CONV_PARAMS.size > len(constants):
                raise ValueError("missing convolution parameters")
            xz, wz, yz, silu, scale = CONV_PARAMS.unpack_from(constants, self.params)
            if (not all(-128 <= z <= 127 for z in (xz, wz, yz)) or
                    silu > 1 or not 2**-126 <= scale < float("inf")):
                raise ValueError("invalid convolution parameters")
            return CONV_PARAMS.size + self.weights + self.m * 4 + 256 * silu
        if self.op == Op.ADD:
            if self.params + ADD_PARAMS.size > len(constants):
                raise ValueError("missing ADD parameters")
            mul, shift, *bias = ADD_PARAMS.unpack_from(constants, self.params)
            if shift > 23 or 128 * abs(mul) + max(map(abs, bias)) >= 1 << 31:
                raise ValueError("invalid ADD parameters")
            return ADD_PARAMS.size
        return 256 if self.op == Op.MAP else 0

    def check(self, sram, ddr, constants):
        for buf in (*self.inputs, self.output):
            buf.check(sram, ddr)
        if any(self.output.overlaps(buf) for buf in self.inputs):
            raise ValueError("overlapping input and output")
        if self.params % 4 or self.params + self.constant_bytes(constants) > len(constants):
            raise ValueError("invalid constant range")
        if self.op in (Op.MAXPOOL, Op.RESIZE) and (self.w > MAX_WIDTH or self.w % 4):
            raise ValueError("invalid vector row width")
        if self.op == Op.CONV:
            # Three rows per four input channels, or three pairs per stem channel.
            lines = 3 * (self.c if self.k == 6 else self.c // 4)
            if (self.k not in (1, 3, 6) or self.stride not in (1, 2) or
                    self.left >= self.k or self.top >= self.k or self.c > 512 or
                    max(self.h, self.w, self.oh, self.ow) > 32767 or
                    (self.k != 6 and self.c % 4) or
                    (self.k == 1 and (self.stride != 1 or (self.h, self.w) != (self.oh, self.ow))) or
                    (self.k == 3 and self.c > 128) or
                    (self.k == 6 and self.c > 4) or
                    (self.k != 1 and (self.w % 4 or self.ow % 4 or
                                      lines * ((self.w + 7) // 8) > LINE_DEPTH)) or
                    (self.oh - 1) * self.stride >= self.h + self.top or
                    (self.ow - 1) * self.stride >= self.w + self.left or
                    (self.oh - 1) * self.stride + self.k < self.h + self.top):
                raise ValueError("invalid convolution geometry")
        elif any((self.m, self.oh, self.ow, self.k, self.stride, self.left, self.top)):
            raise ValueError("unexpected convolution fields")
        if ((self.op not in (Op.ADD, Op.STORE, Op.COPY) and self.b) or
                (self.op not in (Op.LOAD, Op.COPY) and self.pitch) or
                (self.op not in (Op.CONV, Op.MAP, Op.ADD) and self.params)):
            raise ValueError("unexpected operand")
        if self.op in (Op.LOAD, Op.STORE, Op.COPY):
            if self.op != transfer_op(self.a, self.dst):
                raise ValueError("wrong DMA direction")

    def __str__(self):
        text = f"{self.op.name:8} {', '.join(map(str, self.inputs))} -> {self.output}"
        if self.op == Op.CONV:
            text += f" k={self.k} s={self.stride} pad={self.top},{self.left}"
        if self.op in (Op.CONV, Op.MAP, Op.ADD):
            text += f" const+{self.params:#x}"
        return text


def transfer_op(a, dst):
    if (a ^ dst) & SRAM:
        return Op.STORE if a & SRAM else Op.LOAD
    return Op.COPY


@dataclass(frozen=True)
class Program:
    sram: int
    ddr: int
    image: Buffer
    outputs: tuple
    commands: tuple
    constants: bytes
    resident: int = 0  # constant prefix preloaded into the top of SRAM

    def check(self):
        if not (0 <= self.resident <= min(self.sram, len(self.constants)) and
                (self.sram | self.ddr | self.resident | len(self.constants)) % 4 == 0 and
                0 <= self.sram < SRAM and 0 < self.ddr < SRAM and
                1 <= len(self.outputs) <= MAX_OUTPUTS and self.commands):
            raise ValueError("invalid program dimensions")
        for buf in (self.image, *self.outputs):
            if buf.addr & SRAM or buf.pitch:
                raise ValueError("expected packed external I/O")
            buf.check(self.sram, self.ddr)
        for i, output in enumerate(self.outputs):
            if any(output.overlaps(other) for other in (self.image, *self.outputs[:i])):
                raise ValueError("overlapping I/O buffers")
        for pc, cmd in enumerate(self.commands):
            try:
                cmd.check(self.sram - self.resident, self.ddr, self.constants)
                if cmd.params < self.resident < cmd.params + cmd.constant_bytes(self.constants):
                    raise ValueError("parameters cross residency boundary")
            except ValueError as e:
                raise ValueError(f"command {pc}: {e}") from e

    @classmethod
    def decode(cls, data):
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        magic, version, sram, ddr, nout, count, size, resident = HEADER.unpack_from(data)
        if magic != MAGIC or version != VERSION:
            raise ValueError("unsupported FLINT header")
        start = HEADER.size + BUFFER.size * (1 + nout)
        end = start + COMMAND.size * count
        if len(data) != end + size:
            raise ValueError("incorrect stream length")
        image, *outputs = [Buffer(*v) for v in BUFFER.iter_unpack(data[HEADER.size:start])]
        commands = tuple(Command(Op(op), *args) for op, *args in COMMAND.iter_unpack(data[start:end]))
        program = cls(sram, ddr, image, tuple(outputs), commands, data[end:], resident)
        program.check()
        return program
