"""Independent processes, real locks and crash boundaries, no external files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from edit_guard import EditGuard
from versioned_file import RecoveryRequired, VersionChanged, VersionedFile, version

BEFORE = b"one\r\n"
AFTER = b"two\r\n"


def worker(root, fault):
    import versioned_file as vf
    f = VersionedFile(root, "a.txt")
    if fault == "hold":
        with vf._exclusive(f.lock):
            print("locked", flush=True)
            sys.stdin.readline()
        return
    if fault == "race":
        expected = version(f.read())
        print("read", flush=True)
        sys.stdin.readline()
        try:
            f.replace(expected, AFTER)
        except VersionChanged:
            print("stale")
        return
    if fault == "recover":
        print(f.recover())
        return

    write, replace = vf._write_new, os.replace

    def cut_write(path, data):
        if (fault == "pending" and path == f.pending) or (fault == "stage" and path == f.stage):
            with path.open("xb") as out:
                out.write(data[:2])
                out.flush()
                os.fsync(out.fileno())
                os._exit(51)
        write(path, data)

    def cut_replace(source, dest):
        if dest == f.path and fault == "before":
            os._exit(51)
        replace(source, dest)
        if dest == f.path and fault == "after":
            os._exit(51)

    vf._write_new, os.replace = cut_write, cut_replace
    f.replace(version(BEFORE), AFTER)


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.a = self.root / "a.txt"
        self.a.write_bytes(BEFORE)
        self.f = VersionedFile(self.root, "a.txt")

    def child(self, fault):
        return [sys.executable, "-B", str(Path(__file__).resolve()), "worker", str(self.root), fault]

    def crash(self, fault):
        result = subprocess.run(self.child(fault), capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 51, result.stderr)
        with self.assertRaises(RecoveryRequired):
            self.f.read()
        with self.assertRaises(RecoveryRequired):
            self.f.replace(version(BEFORE), b"unverified")

    def recover(self, expected):
        result = subprocess.run(self.child("recover"), capture_output=True, timeout=15, check=True)
        self.assertEqual(result.stdout.strip().decode(), expected)
        self.assertEqual(self.f.recover(), "clean")

    def test_other_process_excluded_until_exit(self):
        with subprocess.Popen(self.child("hold"), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            try:
                self.assertEqual(p.stdout.readline().strip(), b"locked")
                with self.assertRaises(BlockingIOError):
                    self.f.replace(version(BEFORE), AFTER)
                with self.assertRaises(BlockingIOError):
                    self.f.read()
                b = self.root / "b.txt"
                b.write_bytes(BEFORE)
                VersionedFile(self.root, "b.txt").replace(version(BEFORE), AFTER)
                self.assertEqual(self.a.read_bytes(), BEFORE)
                self.assertEqual(b.read_bytes(), AFTER)
            finally:
                p.kill()
                p.wait(10)
        self.f.replace(version(BEFORE), AFTER)
        self.assertEqual(self.f.read(), AFTER)

    def test_stale_process_never_overwrites_new_bytes(self):
        with subprocess.Popen(self.child("race"), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            try:
                self.assertEqual(p.stdout.readline().strip(), b"read")
                self.f.replace(version(BEFORE), b"concurrent\n")
                output, _ = p.communicate(b"go\n", timeout=10)
                self.assertEqual(output.strip(), b"stale")
            finally:
                if p.poll() is None:
                    p.kill()
        self.assertEqual(self.f.read(), b"concurrent\n")

    def test_crash_writing_intent(self):
        self.crash("pending")
        self.recover("not_started")
        self.assertEqual(self.f.read(), BEFORE)

    def test_crash_mid_stage(self):
        self.crash("stage")
        self.recover("prior_intact")
        self.assertEqual(self.f.read(), BEFORE)

    def test_crash_before_publish(self):
        self.crash("before")
        self.recover("prior_intact")
        self.assertEqual(self.f.read(), BEFORE)

    def test_crash_after_publish_never_replays(self):
        self.crash("after")
        self.recover("committed")
        with self.assertRaises(VersionChanged):
            self.f.replace(version(BEFORE), b"bad")
        self.assertEqual(self.f.read(), AFTER)

    def test_conflicting_recovery_preserves_evidence(self):
        self.crash("before")
        self.a.write_bytes(b"third version")
        with self.assertRaises(RecoveryRequired):
            self.f.recover()
        self.assertTrue(self.f.intent.exists())
        self.assertEqual(self.f.stage.read_bytes(), AFTER)
        self.assertEqual(self.a.read_bytes(), b"third version")

    def test_guard_stops_after_lost_commit_receipt(self):
        def dispatch(name, args):
            if name == "read_file":
                return dict(ok=True, content=self.f.read().decode().replace("\r\n", "\n"))
            self.f.replace(version(BEFORE), AFTER)
            raise ConnectionError("receipt lost")

        guard = EditGuard(["a"], lambda k: self.f.read(), dispatch)
        guard.call("read_file", dict(path="a"))
        guard.call("edit_file", dict(path="a", old_string="one", new_string="two"))
        self.assertEqual(guard.stop_reason, "write_uncertain")
        self.assertIsNone(guard.accepted)
        self.assertEqual(self.f.read(), AFTER)

    def test_external_change_after_publish_stops_recovery(self):
        self.crash("after")
        self.a.write_bytes(b"unknown")
        with self.assertRaises(RecoveryRequired):
            self.f.recover()
        self.assertEqual(self.a.read_bytes(), b"unknown")
        self.assertTrue(self.f.intent.exists())

    def test_stage_without_intent_is_not_adopted(self):
        self.f.stage.write_bytes(AFTER)
        with self.assertRaises(RecoveryRequired):
            self.f.recover()
        self.assertEqual(self.f.stage.read_bytes(), AFTER)
        self.assertEqual(self.a.read_bytes(), BEFORE)

    def test_unknown_journal_stops(self):
        self.f.intent.write_bytes(b"invalid")
        with self.assertRaises(RecoveryRequired):
            self.f.recover()
        self.assertTrue(self.f.intent.exists())
        self.assertEqual(self.a.read_bytes(), BEFORE)

    def test_invalid_targets_and_empty_writes(self):
        for bad in ("../a.txt", "./a.txt", "a.txt:stream", ".qwenox-txn/x", "a.txt."):
            with self.assertRaises(ValueError):
                VersionedFile(self.root, bad)
        for rejected in (b"", BEFORE):
            with self.assertRaises(ValueError):
                self.f.replace(version(BEFORE), rejected)
        self.assertEqual(self.f.read(), BEFORE)

    def test_hardlink_rejected(self):
        (self.root / "alias").hardlink_to(self.a)
        with self.assertRaises(ValueError):
            self.f.replace(version(BEFORE), AFTER)
        self.assertEqual(self.a.read_bytes(), BEFORE)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(*sys.argv[2:])
    else:
        unittest.main()
