"""Inspect the KV260 from SSH before any FLINT process calls load_xclbin."""
from pathlib import Path
import filecmp
import hashlib
import os
import re
import shutil
import struct
import subprocess
import uuid

firmware = Path("/lib/firmware/xilinx/flint")
runtime = Path.home() / "flint/runtime"
tree = Path("/sys/firmware/devicetree/base")
drm = Path("/sys/class/drm")


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=8, **kwargs)


def active_app():
    try:
        apps = output("xmutil", "listapps", stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError:
        apps = output("sudo", "-n", "xmutil", "listapps")
    active = [row[0] for row in map(str.split, apps.splitlines())
              if row and row[-1].rstrip(",") == "0"]
    if active != ["flint"]:
        raise ValueError(f"expected flint in slot 0, found {active or 'no active app'}")
    state = Path("/sys/class/fpga_manager/fpga0/state")
    if state.exists():
        status = state.read_text().strip()
        if status != "operating":
            raise ValueError(f"FPGA manager reports {status}")
    return "flint active in slot 0"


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
        if info[1:] == ["mac-v3"]:
            return "mac_i8", 2
        if (len(info) == 4 and info[1] == "npu-v1" and
                info[2] in ("256", "512") and info[3] in ("1", "2")):
            return "flint_npu", int(info[3])
    raise ValueError("expected mac-v3 or npu-v1 firmware")


def bundle():
    firmware_layout()
    lines = (firmware / "SHA256SUMS").read_text().splitlines()
    hashes = {name: digest for digest, name in map(str.split, lines)}
    for name in ("flint.bit.bin", "flint.dtbo", "flint.xclbin", "shell.json", "build-info"):
        data = (firmware / name).read_bytes()
        if not data or hashlib.sha256(data).hexdigest() != hashes.get(name):
            raise ValueError(f"missing or mismatched checksum for {name}")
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
    name, count = firmware_layout()
    required = {(name, f"{name}_{i + 1}") for i in range(count)}
    missing = required - kernels.keys()
    if missing:
        raise ValueError(f"missing compute units {sorted(missing)}")
    if len({kernels[key] for key in required}) != len(required):
        raise ValueError("compute units share an address")
    status = "matches ZOCL" if loaded else "no live UUID to compare"
    return f"{len(kernels)} kernel addresses match, XCLBIN {expected} ({status})"


def libraries():
    if firmware_layout()[0] == "flint_npu":
        if "libxrt_coreutil.so" not in output("ldconfig", "-p"):
            raise ValueError("missing board XRT library")
        return "board XRT library present, make npu-run stages the runner on demand"
    paths = [str(runtime / "runtime-libs"), os.getenv("LD_LIBRARY_PATH", "")]
    env = dict(os.environ, LD_LIBRARY_PATH=":".join(filter(None, paths)))
    system = output("ldconfig", "-p")
    for name in ("host_xrt_conv_test", "yolo-myaccel-driver-aarch64"):
        binary = runtime / name
        if not os.access(binary, os.X_OK):
            raise ValueError(f"missing executable {binary}")
        deps = output("ldd", str(binary), env=env)
        for line in deps.splitlines():
            if "not found" in line:
                raise ValueError(f"{name} needs {line.strip()}")
        xrt_lib = re.search(r"(libxrt_coreutil\.so[.\d]*)\s+=>\s+(\S+)", deps)
        if not xrt_lib:
            raise ValueError(f"cannot identify the XRT library used by {name}")
        soname, resolved = xrt_lib.groups()
        native = re.search(rf"(?m)^\s*{re.escape(soname)}\s+.*=>\s+(\S+)", system)
        if not native or not filecmp.cmp(resolved, native[1], shallow=False):
            raise ValueError(f"cannot match {name}'s {soname} to the board's XRT library")
    return "driver and probe dependencies resolve, XRT library matches the board"


print(f"{os.uname().nodename}  {os.uname().release}  {os.uname().machine}")
print(f"Free disk {shutil.disk_usage(Path.home()).free // 2**20} MiB")
for line in Path("/proc/meminfo").read_text().splitlines():
    if line.startswith(("MemAvailable:", "CmaFree:")):
        print(line)
failed = False
for label, check in [("FPGA", active_app), ("XRT", xrt), ("Firmware", bundle),
                     ("Overlay", live_overlay), ("Runtime", libraries)]:
    try:
        print(f"PASS {label}  {check()}")
    except (OSError, ValueError, IndexError, struct.error, subprocess.SubprocessError) as error:
        print(f"FAIL {label}  {error}")
        failed = True
raise SystemExit(int(failed))
