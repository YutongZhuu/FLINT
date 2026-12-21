#!/usr/bin/python3 -I
"""Root-owned KV260 helper. Consume a firmware archive on stdin, never a path."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path("/lib/firmware/xilinx")
FILES = ("flint.bit.bin", "flint.dtbo", "flint.xclbin", "shell.json", "build-info")
LIMIT = 128 * 1024 * 1024


def stage_firmware(stream, stage):
    # Never extract paths, permissions or links supplied by the caller. Earlier
    # archives contain an interactive install script, which must never run here.
    seen = set()
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for item in archive:
            if item.name == "." and item.isdir():
                continue
            name = item.name[2:] if item.name.startswith("./") else item.name
            if (not item.isreg() or item.sparse is not None or name in seen or
                    name not in (*FILES, "SHA256SUMS", "install.sh")):
                raise ValueError("unexpected, duplicate or non-regular firmware entry")
            seen.add(name)
            limit = LIMIT if name in FILES[:3] else 4096
            if not 0 < item.size <= limit:
                raise ValueError(f"invalid size for {name}")
            if name == "install.sh":
                continue
            target = stage / name
            with archive.extractfile(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(0o644)

    if not set((*FILES, "SHA256SUMS")) <= seen:
        raise ValueError("incomplete FLINT firmware")
    # Validate the exact manifest written by scripts/vitis/build.sh.
    manifest = []
    for name in FILES:
        digest = hashlib.sha256()
        with (stage / name).open("rb") as source:
            for block in iter(lambda: source.read(65536), b""):
                digest.update(block)
        manifest.append(f"{digest.hexdigest()}  {name}\n")
    if (stage / "SHA256SUMS").read_bytes() != "".join(manifest).encode():
        raise ValueError("firmware checksum mismatch")
    if json.loads((stage / "shell.json").read_bytes()) != {"shell_type": "XRT_FLAT", "num_slots": "1"}:
        raise ValueError("invalid FLINT shell")
    if not re.fullmatch(rb"(0|1|counters|trace) npu-v1 (256|512) [12]\n", (stage / "build-info").read_bytes()):
        raise ValueError("invalid FLINT build metadata")


def xmutil(*args):
    subprocess.run(["xmutil", *args], check=True, cwd="/", stdin=subprocess.DEVNULL,
                   env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root"})


def deploy(stream):
    active = ROOT / "flint"
    previous = ROOT / ".flint.previous"
    with (ROOT / ".flint.lock").open("a") as lock, TemporaryDirectory(dir=ROOT, prefix=".flint.") as d:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        staged = Path(d) / "flint"
        staged.mkdir()
        stage_firmware(stream, staged)
        staged.chmod(0o755)
        if active.is_symlink() or previous.is_symlink():
            raise ValueError("refusing a linked firmware directory")
        if previous.exists():
            shutil.rmtree(previous)
        xmutil("listapps")
        xmutil("unloadapp")
        if active.exists():
            active.rename(previous)
        try:
            staged.rename(active)
            xmutil("loadapp", "flint")
        except (OSError, subprocess.CalledProcessError):
            if active.exists():
                active.rename(staged)
            if previous.exists():
                previous.rename(active)
                xmutil("loadapp", "flint")
            raise
        xmutil("listapps")


if __name__ == "__main__":
    if len(sys.argv) != 1 or os.geteuid() != 0:
        sys.exit("FLINT_ERROR stage=hls-deploy Expected root and no arguments")
    try:
        deploy(sys.stdin.buffer)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FLINT_ERROR stage=hls-deploy {exc}")
    print("FLINT_INFO stage=hls-deploy Activated firmware.")
