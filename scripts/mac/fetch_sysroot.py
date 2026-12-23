"""Extract selected Ubuntu arm64 packages without installing anything on the host."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def packages(mirror, suite, wanted):
    missing = {f"Package: {name}".encode() for name in wanted}
    found = {}
    for pocket in (f"{suite}-updates", f"{suite}-security", suite):
        for component in ("main", "universe"):
            url = f"{mirror}/dists/{pocket}/{component}/binary-arm64/Packages.gz"
            print(f"FLINT_INFO stage=sysroot Index {url}", flush=True)
            try:
                with urlopen(url, timeout=60) as response:
                    data = gzip.decompress(response.read())
            except (OSError, EOFError) as error:
                print(f"FLINT_WARN stage=sysroot Could not read {url}: {error}", file=sys.stderr)
                continue
            for stanza in data.split(b"\n\n"):
                header = stanza.partition(b"\n")[0]
                if header not in missing:
                    continue
                fields = dict(line.split(": ", 1) for line in stanza.decode().splitlines()
                              if ": " in line and not line.startswith(" "))
                found[fields["Package"]] = fields
                missing.remove(header)
            if not missing:
                return [found[name] for name in wanted]
    raise ValueError("missing Ubuntu packages: " + ", ".join(sorted(set(wanted) - found.keys())))


def download(mirror, cache, fields):
    name = Path(fields["Filename"]).name
    path = cache / name

    def valid(file):
        return (file.is_file() and file.stat().st_size == int(fields["Size"]) and
                hashlib.sha256(file.read_bytes()).hexdigest() == fields["SHA256"])

    if not valid(path):
        print(f"FLINT_INFO stage=sysroot Fetch {name}", flush=True)
        with TemporaryDirectory(dir=cache) as tmp:
            pending = Path(tmp) / name
            with urlopen(f"{mirror}/{fields['Filename']}", timeout=60) as response, pending.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not valid(pending):
                raise ValueError(f"size or SHA256 mismatch for {name}")
            pending.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="build the isolated Arm link-check sysroot")
    args = parser.parse_args()
    mirror = os.getenv("UBUNTU_PORTS_MIRROR") or "https://ports.ubuntu.com/ubuntu-ports"
    if args.check:
        suite, gcc = "noble", 13
        cache, root = Path("build/arm-check/debs"), Path("build/arm-check/sysroot")
    else:
        suite, gcc = os.getenv("UBUNTU_SUITE") or "jammy", 12
        cache = Path(os.getenv("AARCH64_SYSROOT_DEB_DIR") or f"build/aarch64-sysroot-{suite}-debs")
        root = Path(os.getenv("AARCH64_SYSROOT") or f"build/aarch64-linux-{suite}-sysroot")
    wanted = [f"gcc-{gcc}-base", "libc6", "libc6-dev", "libgcc-s1", f"libgcc-{gcc}-dev",
              "libstdc++6", f"libstdc++-{gcc}-dev", "linux-libc-dev", "libuuid1", "uuid-dev"]
    if args.check:
        wanted.extend(["libxrt-dev", "libxrt1"])
    cache.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    # Validate the entire selection before extracting. Old cache entries stay out.
    files = [download(mirror, cache, entry) for entry in packages(mirror, suite, wanted)]
    for deb in files:
        print(f"FLINT_INFO stage=sysroot Unpack {deb.name}")
        with TemporaryDirectory() as tmp:
            subprocess.run(["ar", "-x", deb.absolute()], cwd=tmp, check=True)
            archive, = Path(tmp).glob("data.tar.*")
            subprocess.run(["tar", "-xf", archive, "-C", root], check=True)
    # Noble's linker scripts reference /lib on a merged-/usr filesystem.
    if args.check and not (root / "lib").exists():
        (root / "lib").symlink_to("usr/lib")
    print(f"FLINT_OUTPUT stage=sysroot path={root.absolute()}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"FLINT_ERROR stage=sysroot {error}") from error
