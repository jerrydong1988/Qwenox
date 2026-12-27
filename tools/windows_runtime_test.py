"""Metadata-only regression tests for the self-contained Windows bundle."""
from pathlib import Path
import json
import tempfile
import unittest
import argparse

import package_windows_runtime as package


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        active, legacy, launchers = root/"active", root/"old", root/"launchers"
        self.dest = root/"out"
        for directory, names in ((active, ["qwenox-engine-win.exe", "qwenox-api-win.exe"]),
                                 (legacy, ["gdec-win.exe", "gdec-api-win.exe", *package.HELPERS])):
            directory.mkdir()
            for f in (*names, *package.DLLS):
                (directory / f).write_text(directory.name + f)
            for lib in package.LIBS:
                db = directory/lib/"library"/"gfx1151"
                db.mkdir(parents=True)
                (db/"test.dat").write_text(directory.name)
        launchers.mkdir()
        for f in package.LAUNCHERS:
            (launchers/f).write_text(f)
        self.args = argparse.Namespace(
            current=active, legacy=legacy, utilities=None, launchers=launchers,
            flash_api=legacy/"gdec-api-win.exe", api_35b=active/"qwenox-api-win.exe",
            commit="a"*40, destination=self.dest)
        package.assemble(self.args)
        self.manifest = self.dest / "runtime.json"

    def test_isolated_dependencies(self):
        spec = json.loads(self.manifest.read_text())
        for role, prefix in (("active", "active"), ("legacy", "old")):
            path = self.dest / spec[role]["directory"]
            self.assertTrue((path/spec[role]["engine"]).read_text().startswith(prefix))
            self.assertTrue((path/"rocblas.dll").read_text().startswith(prefix))
            self.assertEqual((path/spec[role]["api_flash"]).read_bytes(), self.args.flash_api.read_bytes())
        self.assertEqual((self.dest/spec["active"]["directory"]/spec["active"]["api_35b"]).read_bytes(),
                         self.args.api_35b.read_bytes())
        self.assertFalse(any(p.is_symlink() or p.is_junction() for p in self.dest.rglob("*")))
        with self.assertRaises(ValueError):
            package.assemble(self.args)

    def test_drift(self):
        (self.dest/"build"/"legacy"/"gdec-win.exe").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            package.verify(self.dest)

    def test_wrong_role(self):
        spec = json.loads(self.manifest.read_text())
        spec["active"]["api_flash"] = spec["active"]["api_35b"]
        self.manifest.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "layout"):
            package.verify(self.dest)

    def test_flat_aliases(self):
        (self.dest/"build"/"qwenox-win.exe").write_bytes(b"obsolete")
        with self.assertRaisesRegex(ValueError, "Obsolete"):
            package.verify(self.dest)


if __name__ == "__main__":
    unittest.main()
