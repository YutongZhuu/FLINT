"""Check package selection and recovery against a local Ubuntu mirror."""
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.mac.fetch_sysroot import download, packages


class TestSysroot(unittest.TestCase):
    @patch("builtins.print")
    def test_package_cache(self, _):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            cache.mkdir()
            source = root / "xrt.deb"
            source.write_bytes(b"new")
            index = root / "dists/noble-updates/main/binary-arm64/Packages.gz"
            index.parent.mkdir(parents=True)
            fields = (f"Filename: {source.name}\nSize: 3\n"
                      f"SHA256: {hashlib.sha256(b'new').hexdigest()}\n")
            index.write_bytes(gzip.compress(("Package: other\n\nPackage: xrt\n" + fields).encode()))
            entry, = packages(root.as_uri(), "noble", ["xrt"])
            cached = cache / source.name
            cached.write_bytes(b"old")
            self.assertEqual(download(root.as_uri(), cache, entry).read_bytes(), b"new")
            source.write_bytes(b"bad")
            self.assertEqual(download(root.as_uri(), cache, entry).read_bytes(), b"new")
            cached.unlink()
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download(root.as_uri(), cache, entry)
            self.assertEqual(list(cache.iterdir()), [])
