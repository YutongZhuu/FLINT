"""Functional interpreter. The execution path consumes only bytes and an INT8 image."""
from collections import Counter

import numpy as np

from .isa import ADD_PARAMS, COMMAND, CONV_PARAMS, SRAM, Op, Program


def _bursts(start, words, span):
    """Unit-stride loops in 32-bit words, split at 64 beats and 4 KiB pages."""
    def requests(n):
        return (n + 63) // 64

    full, tail = divmod(words, span)
    count = full * requests(span) + requests(tail)
    for cut in range(1024 - start % 1024, words, 1024):
        left = cut % span
        right = min(span - left, words - cut)
        count += requests(left) + requests(right) - requests(left + right)
    return count


def _activation_reads(cmd, x):
    """Estimate gmem1 read requests on the 16-channel KV260 kernel."""
    start, words = x.addr // 4, x.size // 4
    if cmd.op == Op.MAXPOOL:
        return words  # Conditional reads inside the padded row loop.
    if cmd.op == Op.RESIZE or (cmd.op == Op.CONV and cmd.k != 1):
        return cmd.passes * _bursts(start, words, x.w // 4)

    def planes(span):
        return sum(_bursts(start + i * (x.plane // 4), words // x.c, span) for i in range(x.c))

    if cmd.op == Op.CONV:
        return sum(planes(span) for _, _, span in cmd.mac_blocks())
    if x.plane != x.h * x.w or cmd.output.plane != x.h * x.w:
        return planes(128)
    return _bursts(start, words, 128)


def traffic(cmd, constants, resident=0):
    """Logical data-port requests, including repeated passes and tile halos."""
    counts = Counter(commands=1, command_bytes=COMMAND.size)
    for x in cmd.inputs:
        port = "sram_read" if x.addr & SRAM else "ddr_read"
        counts[port] += x.size * cmd.passes
        if not x.addr & SRAM:
            counts["gmem1_reads"] += _activation_reads(cmd, x)
    y = cmd.output
    counts["sram_write" if y.addr & SRAM else "ddr_write"] += y.size
    count = cmd.constant_bytes(constants)
    if cmd.params < resident:
        counts["sram_read"] += count
        counts["pinned_read"] += count
    else:
        counts["constants"] += count
    if cmd.op == Op.CONV:
        counts["macs"] += cmd.weights * cmd.oh * cmd.ow
    return counts


def measure(program):
    counts = Counter()
    # The planner reuses the image only after its last read, including
    # pitched halo reads. Only the final contents of each head survive.
    image_live = True
    image_reads = 0
    for cmd in program.commands:
        counts.update(traffic(cmd, program.constants, program.resident))
        if image_live:
            image_reads += sum(x.size * cmd.passes for x in cmd.inputs if program.image.overlaps(x))
            image_live = not program.image.overlaps(cmd.output)
    counts["host_input"] = program.image.size
    counts["host_output"] = sum(x.size for x in program.outputs)
    counts["spill_read"] = counts["ddr_read"] - image_reads
    counts["spill_write"] = counts["ddr_write"] - counts["host_output"]
    counts["ddr_total"] = sum(counts[k] for k in ("ddr_read", "ddr_write", "constants", "command_bytes"))
    counts["ddr_cold"] = counts["ddr_total"] + program.resident
    return counts


def conv(cmd, x, constants):
    xz, wz, yz, silu, scale = CONV_PARAMS.unpack_from(constants, cmd.params)
    pos = cmd.params + CONV_PARAMS.size
    weight = np.frombuffer(constants, np.int8, cmd.weights, pos).reshape(cmd.m, -1)
    pos += cmd.weights
    bias = np.frombuffer(constants, "<i4", cmd.m, pos)
    # Bound every partial dot product, independent of the reduction order.
    # BLAS can use FP32 while each integer is exactly representable.
    filters = weight.astype(np.int32) - wz
    bound = np.abs(filters).sum(axis=1).max() * max(128 + xz, 127 - xz)
    dtype = np.float32 if bound <= 1 << 24 else np.int32
    # After cropping a halo the last output can need additional zero padding.
    bottom = max(0, (cmd.oh - 1) * cmd.stride + cmd.k - cmd.top - cmd.h)
    right = max(0, (cmd.ow - 1) * cmd.stride + cmd.k - cmd.left - cmd.w)
    a = np.pad(x.astype(dtype) - xz, ((0, 0), (cmd.top, bottom), (cmd.left, right)))
    windows = np.lib.stride_tricks.sliding_window_view(a, (cmd.k, cmd.k), axis=(1, 2))
    windows = windows[:, :cmd.oh * cmd.stride:cmd.stride, :cmd.ow * cmd.stride:cmd.stride]
    pixels = windows.transpose(1, 2, 0, 3, 4).reshape(cmd.oh * cmd.ow, -1)
    acc = np.dot(filters.astype(dtype, copy=False), pixels.T)
    biased = acc.astype(np.int64) + bias[:, None]
    rounded = np.rint(biased.astype(np.float32) * np.float32(scale))
    q = (rounded + yz).clip(-128, 127).astype(np.int8).reshape(cmd.output.shape)
    if silu:
        lut = np.frombuffer(constants, np.int8, 256, pos + cmd.m * 4)
        q = lut[q.astype(np.int16) + 128]
    return q


def compute(cmd, operands, constants):
    x = operands[0]
    if cmd.op == Op.CONV:
        return conv(cmd, x, constants)
    if cmd.op == Op.MAP:
        table = np.frombuffer(constants, np.int8, 256, cmd.params)
        return table[x.astype(np.int16) + 128]
    if cmd.op == Op.ADD:
        mul, shift, *bias = ADD_PARAMS.unpack_from(constants, cmd.params)
        term = np.asarray(bias, dtype=np.int32)[operands[1].astype(np.int16) + 128]
        acc = x.astype(np.int32) * mul + term
        return (acc >> shift).clip(-128, 127).astype(np.int8)
    if cmd.op == Op.RESIZE:
        return x.repeat(2, axis=1).repeat(2, axis=2)
    if cmd.op == Op.MAXPOOL:
        padded = np.pad(x, ((0, 0), (2, 2), (2, 2)), constant_values=-128)
        return np.lib.stride_tricks.sliding_window_view(padded, (5, 5), axis=(1, 2)).max((-2, -1))
    if cmd.op in (Op.LOAD, Op.STORE, Op.COPY):
        return x
    raise ValueError(f"unsupported command {cmd.op}")


def run(data, image, memory_limit=256 << 20):
    program = Program.decode(data)
    if image.shape != program.image.shape or image.dtype != np.int8:
        raise ValueError(f"expected INT8 image {program.image.shape}")
    if program.ddr + program.sram > memory_limit:
        raise ValueError("program exceeds simulator memory limit")
    # Track initialization separately so that a missing DMA cannot read zeros.
    memory = [np.empty(size, np.int8) for size in (program.ddr, program.sram)]
    ready = [np.zeros_like(bank, dtype=bool) for bank in memory]

    def view(banks, buf):
        bank = banks[bool(buf.addr & SRAM)]
        return np.ndarray(buf.shape, bank.dtype, bank, buf.offset, (buf.plane, buf.w, 1))

    def write(buf, value):
        view(memory, buf)[:] = value
        view(ready, buf)[:] = True

    def read(buf, pc):
        if not view(ready, buf).all():
            raise ValueError(f"read before write at {pc}: {buf}")
        return view(memory, buf)

    # Model one cold fill. Across frames the reserved suffix is immutable.
    pinned = memory[1][program.sram - program.resident:]
    if program.resident:
        pinned[:] = np.frombuffer(program.constants, np.int8, program.resident)
    write(program.image, image)
    for pc, cmd in enumerate(program.commands):
        operands = [read(buf, pc) for buf in cmd.inputs]
        constants = pinned if cmd.params < program.resident else program.constants
        write(cmd.output, compute(cmd, operands, constants))
    return tuple(read(buf, "output").copy() for buf in program.outputs)
