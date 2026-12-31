"""Exercise the Windows carrier layout with miniature, synthetic ASAR files."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from ptc_worker import stage_worker, verify_worker, _MEMBER


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.app = root / "Installed application"
        self.cli = self.app / "resources/runtime/cli/bin/dsh.cmd"
        self.cli.parent.mkdir(parents=True)
        self.cli.write_bytes(b"fixture")
        self.exe = self.app / "DeepSeek Harness.exe"
        self.exe.write_bytes(b"fixture")
        self.archive = self.app / "resources/app.asar"
        self.private = root / "independent session"
        self.private.mkdir()
        self.target = self.private / "ptc-worker.mjs"
        self.code = b"// test data only\n"
        self.expected = hashlib.sha256(self.code).hexdigest()

    def archive_worker(self, **kwargs):
        entry = dict(size=len(self.code), offset="3", integrity=dict(algorithm="SHA256", hash=self.expected))
        entry.update(kwargs)
        for segment in reversed(_MEMBER.split("/")):
            entry = {"files": {segment: entry}}
        data = json.dumps(entry).encode()
        padded = data + b"\0" * (-len(data) % 4)
        header = struct.pack("<IIII", 4, 8 + len(padded), 4 + len(padded), len(data))
        self.archive.write_bytes(header + padded + b"xxx" + self.code)

    def test_stages_exact_member_and_changes_only_launch(self):
        self.archive_worker()
        before = self.archive.read_bytes()
        patch, digest = stage_worker(self.cli, self.private)
        self.assertEqual(patch, dict(id="ptc-runtime", config=dict(launch=dict(
            kind="node-script", executable=str(self.exe), bootstrapPath=str(self.target)))))
        self.assertEqual(digest, self.expected)
        self.assertEqual(self.target.read_bytes(), self.code)
        self.assertEqual(self.archive.read_bytes(), before)
        self.assertEqual(list(self.private.iterdir()), [self.target])

    def test_never_overwrite_existing_worker(self):
        self.archive_worker()
        self.target.write_bytes(b"other job")
        with self.assertRaises(FileExistsError):
            stage_worker(self.cli, self.private)
        self.assertEqual(self.target.read_bytes(), b"other job")

    def test_bad_header_and_extent(self):
        for raw in [b"123", struct.pack("<IIII", 4, 10, 7, 0xffffffff)]:
            self.archive.write_bytes(raw)
            with self.assertRaises(ValueError):
                stage_worker(self.cli, self.private)
        for kwargs in [dict(size=0), dict(size=2**32), dict(offset="-1"),
                       dict(offset="10"), dict(link="another"), dict(unpacked=True)]:
            self.archive_worker(**kwargs)
            with self.assertRaises(ValueError):
                stage_worker(self.cli, self.private)
        self.assertFalse(self.target.exists())

    def test_integrity_or_version_mismatch(self):
        self.archive_worker(integrity=dict(algorithm="SHA256", hash="0"*64))
        with self.assertRaisesRegex(ValueError, "integrity"):
            stage_worker(self.cli, self.private)
        self.assertFalse(self.target.exists())
        self.archive_worker()
        stage_worker(self.cli, self.private)
        self.target.write_bytes(b"different")
        with self.assertRaises(ValueError):
            verify_worker(self.target, self.expected)

    def test_hardlinked_worker_rejected(self):
        self.archive_worker()
        stage_worker(self.cli, self.private)
        (self.private / "alias").hardlink_to(self.target)
        with self.assertRaises(ValueError):
            verify_worker(self.target, self.expected)

    def test_wrong_carrier_and_missing_executable(self):
        self.archive_worker()
        with self.assertRaises(ValueError):
            stage_worker(self.exe, self.private)
        self.exe.unlink()
        with self.assertRaises(ValueError):
            stage_worker(self.cli, self.private)


if __name__ == "__main__":
    unittest.main()
