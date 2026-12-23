"""Inspect the KV260 from SSH before any FLINT process calls load_xclbin."""
from pathlib import Path
import hashlib
import os
import re
from shlex import quote
import shutil
import struct
import subprocess
import sys
import uuid

firmware = Path("/lib/firmware/xilinx/flint")
tree = Path("/sys/firmware/devicetree/base")
drm = Path("/sys/class/drm")
overlays = Path("/sys/kernel/config/device-tree/overlays")
manager = Path("/sys/class/fpga_manager/fpga0/state")


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=8, **kwargs)


def active_app():
    try:
        apps = output("xmutil", "listapps", stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        # Some xmutil releases require root even for listapps. libdfx writes
        # the overlay filename and the kernel reports its application status.
        paths = [path for path in overlays.glob("*/path")
                 if path.read_text().strip() in ("flint.dtbo", "xilinx/flint/flint.dtbo")]
        if len(paths) != 1 or paths[0].with_name("status").read_text().strip() != "applied":
            raise ValueError("xmutil unavailable and no unique applied flint.dtbo in configfs")
        detail = "flint.dtbo applied in configfs"
    else:
        active = [row[0] for row in map(str.split, apps.splitlines())
                  if row and row[-1].rstrip(",") == "0"]
        if active != ["flint"]:
            raise ValueError(f"expected flint in slot 0, found {active or 'no active app'}")
        detail = "flint active in slot 0"
    if manager.exists():
        status = manager.read_text().strip()
        if status != "operating":
            raise ValueError(f"FPGA manager reports {status}")
    return detail


def xrt():
    report = output("xbutil", "examine")
    section = re.split(r"(?m)^\s*XRT\s*$", report)[-1]
    versions = dict(re.findall(r"(?m)^\s*(Version|ZOCL)\s*:\s*([\d.]+)", section))
    user, driver = versions.get("Version"), versions.get("ZOCL")
    if not user or not driver or user.split(".")[:2] != driver.split(".")[:2]:
        raise ValueError(f"check XRT {user} and ZOCL {driver} with xbutil examine")
    if not re.search(r"(?m)^\s*\[.*\].*\bYes\s*$", report):
        raise ValueError("xbutil examine shows no ready device")
    nodes = ("/dev/dri/renderD128", "/dev/zocl", "/dev/xocl")
    if not any(os.access(node, os.R_OK | os.W_OK) for node in nodes):
        raise ValueError("no accessible XRT device node")
    return f"XRT {user}, ZOCL {driver}, device ready"


def firmware_layout():
    info = (firmware / "build-info").read_text().split()
    if info and info[0] in ("0", "1", "counters", "trace"):
        if (len(info) == 4 and info[1] == "npu-v1" and
                info[2] in ("256", "512") and info[3] in ("1", "2")):
            return info
    raise ValueError("expected npu-v1 firmware")


def bundle():
    mode, abi, kib, cus = firmware_layout()
    lines = (firmware / "SHA256SUMS").read_text().splitlines()
    hashes = {name: digest for digest, name in map(str.split, lines)}
    for name in ("flint.bit.bin", "flint.dtbo", "flint.xclbin", "shell.json", "build-info"):
        data = (firmware / name).read_bytes()
        if not data or hashlib.sha256(data).hexdigest() != hashes.get(name):
            raise ValueError(f"missing or mismatched checksum for {name}")
    print(f"FLINT_FIRMWARE profile={mode} abi={abi} sram_kib={kib} cus={cus} "
          f"xclbin_sha256={hashes['flint.xclbin']}")
    return "installed bitstream, overlay, XCLBIN and metadata match SHA256SUMS"


def live_overlay():
    # Read xclbin2 metadata offline, never through device.load_xclbin().
    # https://github.com/Xilinx/XRT/blob/2022.1/src/runtime_src/core/include/xclbin.h
    data = (firmware / "flint.xclbin").read_bytes()
    if data[:8] != b"xclbin2\0" or struct.unpack_from("<Q", data, 304)[0] != len(data):
        raise ValueError("invalid xclbin2 header")
    expected = uuid.UUID(bytes=data[416:432])
    if not expected.int:
        raise ValueError("missing XCLBIN UUID")
    # ZOCL may have no registered UUID until the first XRT load.
    loaded = False
    for path in drm.glob("renderD*/device/xclbinid"):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            current = uuid.UUID(line.split()[-1])
            if current.int and current != expected:
                raise ValueError(f"ZOCL has {current}, installed XCLBIN is {expected}")
            loaded |= bool(current.int)

    sections, = struct.unpack_from("<I", data, 448)
    if not 0 < sections <= 65536 or 456 + sections * 40 > len(data):
        raise ValueError("invalid XCLBIN section table")
    for i in range(sections):
        kind, offset, size = struct.unpack_from("<I20xQQ", data, 456 + 40 * i)
        if kind == 8:  # IP_LAYOUT
            break
    else:
        raise ValueError("missing XCLBIN IP_LAYOUT")
    count, = struct.unpack_from("<I", data, offset)
    if size < 8 + 80 * count or offset + size > len(data):
        raise ValueError("invalid XCLBIN IP_LAYOUT")
    kernels = {}
    for i in range(count):
        kind, address, name = struct.unpack_from("<I4xQ64s", data, offset + 8 + 80 * i)
        if kind != 1:  # IP_KERNEL
            continue
        kernel, _, instance = name.split(b"\0")[0].decode().partition(":")
        if not re.fullmatch(r"\w+", kernel) or not re.fullmatch(r"\w+", instance or kernel):
            raise ValueError("invalid XCLBIN kernel name")
        symbol = tree / "__symbols__" / (instance or kernel)
        if symbol.is_file():
            node = tree / symbol.read_bytes().rstrip(b"\0").decode().lstrip("/")
        else:
            node = next(tree.rglob(f"{kernel}@{address:x}"), None)
        # The KV260 overlay encodes the base address as two big-endian cells.
        reg = (node / "reg").read_bytes() if node else b""
        if len(reg) < 16 or int.from_bytes(reg[:8], "big") != address:
            raise ValueError(f"live device tree does not map {kernel} at {address:#x}")
        kernels[(kernel, instance)] = address
    count = int(firmware_layout()[3])
    required = {("flint_npu", f"flint_npu_{i + 1}") for i in range(count)}
    missing = required - kernels.keys()
    if missing:
        raise ValueError(f"missing compute units {sorted(missing)}")
    if len({kernels[key] for key in required}) != len(required):
        raise ValueError("compute units share an address")
    status = "matches ZOCL" if loaded else "no live UUID to compare"
    return f"{len(kernels)} kernel addresses match, XCLBIN {expected} ({status})"


def libraries():
    if "libxrt_coreutil.so" not in output("ldconfig", "-p"):
        raise ValueError("missing board XRT library")
    return "board XRT library present"


if __name__ == "__main__":
    system = os.uname()
    print(f"FLINT_BOARD host={system.nodename} kernel={system.release} arch={system.machine} "
          f"disk_free_bytes={shutil.disk_usage(Path.home()).free}")
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "CmaFree:")):
            key = "available" if line.startswith("MemAvailable:") else "cma_free"
            print(f"FLINT_BOARD_MEMORY kind={key} size_bytes={int(line.split()[1]) * 1024}")
    failed = False
    for label, check in [("fpga", active_app), ("xrt", xrt), ("firmware", bundle),
                         ("overlay", live_overlay), ("runtime", libraries)]:
        try:
            print(f"FLINT_VERIFY stage=health check={label} status=pass detail={quote(check())}")
        except (OSError, ValueError, IndexError, struct.error, subprocess.SubprocessError) as error:
            print(f"FLINT_ERROR stage=health check={label} {error}", file=sys.stderr)
            failed = True
    raise SystemExit(int(failed))
