"""Native FLNT kernel harness with guard bytes and logical port counters."""
import ctypes as ct
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np

from scripts.npu import machine
from scripts.npu.isa import BUFFER, COMMAND, HEADER, MAGIC, VERSION, Buffer, Program

BUILD = Path("build/npu").resolve()


def pack_fixture(program):
    """Build synthetic kernel inputs for isolated opcode and corruption tests."""
    program.check()
    header = HEADER.pack(MAGIC, VERSION, program.sram, program.ddr, len(program.outputs),
                         len(program.commands), len(program.constants), program.resident)
    io = b"".join(BUFFER.pack(b.addr, *b.shape) for b in (program.image, *program.outputs))
    code = b"".join(COMMAND.pack(*astuple(cmd)) for cmd in program.commands)
    return header + io + code + program.constants


class Engine:
    def __init__(self, kib, channels=16):
        self.capacity = kib * 1024
        suffix = "" if channels == 16 else f"x{channels}"
        lib = ct.CDLL(str(BUILD / f"engine{kib}{suffix}.so"))
        self.words = (ct.c_uint64 * 4).in_dll(lib, "mac_words")
        self.beats = (ct.c_uint64 * 2).in_dll(lib, "program_beats")
        self.iterations = ct.c_uint64.in_dll(lib, "mac_iterations")
        self.stripes = ct.c_uint64.in_dll(lib, "mac_stripes")
        self.bubbles = ct.c_uint64.in_dll(lib, "mac_bubbles")
        self.batches = ct.c_uint64.in_dll(lib, "mac_batches")
        self.point_reads = ct.c_uint64.in_dll(lib, "mac_point_reads")
        self.spatial_reads = ct.c_uint64.in_dll(lib, "mac_spatial_reads")
        self.write_runs = ct.c_uint64.in_dll(lib, "mac_write_runs")
        self.stages = (ct.c_uint64 * 5).in_dll(lib, "mac_stages")
        self.kernel = lib.flint_npu
        self.kernel.argtypes = [ct.c_void_p] * 3 + [ct.c_uint32] * 2 + [ct.c_uint64]
        self.kernel.restype = None

    def launch(self, program, image, tag=0, patch=None, truncate=0, binary=None):
        code = np.frombuffer(binary if binary is not None else pack_fixture(program), "<u4").copy()
        for index, value in (patch or {}).items():
            code[index] = value
        size = code.nbytes - truncate
        # Poison the final partial beat. It must never supply a valid word.
        code = code[:size // 4]
        code = np.pad(code, (0, -len(code) % 8), constant_values=0xdeadbeef)
        # Fresh poisoned DDR for each launch. Only the prefix in SRAM may persist.
        storage = np.full(program.ddr + 128, -31, np.int8)
        arena = storage[64:-64]
        arena[program.image.addr:program.image.end] = image.ravel()
        status = np.full(4, 0xffffffff, "<u4")
        self.words[:] = [0] * 4
        self.beats[:] = [0, 0]
        self.iterations.value = self.stripes.value = self.bubbles.value = 0
        self.batches.value = self.point_reads.value = self.spatial_reads.value = self.write_runs.value = 0
        self.stages[:] = [0] * 5
        self.kernel(code.ctypes.data, arena.ctypes.data, status.ctypes.data,
                    size, arena.nbytes, tag)
        assert self.beats[1] <= code.nbytes // 32, "read beyond the final program beat"
        np.testing.assert_array_equal(storage[:64], -31)
        np.testing.assert_array_equal(storage[-64:], -31)
        return tuple(map(int, status)), arena

    def check(self, program, image, heads, tag=0, warm=False, binary=None):
        status, arena = self.launch(program, image, tag, binary=binary)
        filled = 0 if warm else program.resident
        np.testing.assert_equal(status, (0, len(program.commands), filled, self.capacity))
        counts = machine.measure(program)
        reads, weights, metadata, writes = (4 * n for n in self.words)
        np.testing.assert_equal((reads, weights + metadata, writes),
                                (counts["ddr_read"], counts["constants"] + filled, counts["ddr_write"]))
        for i, buf in enumerate(program.outputs):
            actual = arena[buf.addr:buf.end].reshape(buf.shape)
            np.testing.assert_array_equal(actual, heads[i], err_msg=f"head {i}")

    def check_conv(self, cmd, image, params, expected):
        # Isolate a single descriptor in a DDR-only FLNT program.
        op = replace(cmd, a=0, dst=image.nbytes, params=0)
        p = Program(0, image.nbytes + expected.nbytes, Buffer(0, *image.shape),
                    (op.output,), (op,), params)
        self.check(p, image, [expected])
