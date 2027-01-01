"""Crash and contention tests. The external file deliberately allows duplicate appends."""
from pathlib import Path
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest

from verified_workflow import Step, run_verified
from workflow_journal import Journal


def worker(directory, mode):
    db = directory / "journal.db"
    log = directory / "writes"
    journal = Journal(db, "stable", "v2" if mode == "changed" else "v1",
                      resume_only=mode in ("resume", "lookup", "changed", "bad"))
    def generate(body):
        if mode == "cached":
            raise AssertionError("unexpected generation")
        receipts = [m for m in body["messages"] if m["role"] == "tool"]
        if receipts:
            assert json.loads(receipts[0]["content"]) == {"ticket": "Q9"}
            if mode == "after":
                os._exit(73)
            return dict(choices=[dict(finish_reason="stop", message=dict(role="assistant", content="Q9"))])
        call = dict(type="function", id=str(os.getpid()), function=dict(name="append", arguments='{"n":1}'))
        return dict(choices=[dict(finish_reason="tool_calls", message=dict(role="assistant",tool_calls=[call]))])

    def receipt(cid):
        return dict(tool_call_id=cid, name="append", ok=True, result=dict(ticket="Q9"))

    def dispatch(cid, name, args):
        if mode == "before":
            os._exit(71)
        with log.open("a", encoding="utf8") as f:
            f.write(cid + "\n")
            f.flush()
            os.fsync(f.fileno())
        if mode == "during":
            os._exit(72)
        if mode == "race":
            time.sleep(.2)
        return receipt(cid)

    def lookup(cid, name, args):
        if not log.exists() or log.read_text().splitlines() != [cid]:
            return None
        return receipt("wrong" if mode == "bad" else cid)

    steps = [Step("append", lambda args, log: args == {"n": 1},
                  lambda args, result, log: result == {"ticket": "Q9"})]
    return run_verified("append once", [dict(type="function",function=dict(name="append"))],
                        steps, generate, dispatch, lambda log: log[-1]["result"]["ticket"],
                        journal=journal, lookup=lookup if mode in ("lookup","bad") else None)


class DurableTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve()
        self.writes = self.path / "writes"

    def launch(self, mode):
        return subprocess.Popen([sys.executable, "-B", __file__, str(self.path), mode],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def invoke(self, mode, code=0):
        proc = self.launch(mode)
        out, err = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, code, err)
        if not code:
            return json.loads(out)

    def test_crash_before_effect_is_not_an_automatic_retry(self):
        self.invoke("before", 71)
        self.assertTrue(self.invoke("resume")["unconfirmed"])
        self.assertFalse(self.invoke("lookup")["completed"])
        self.assertFalse(self.writes.exists())

    def test_crash_after_effect_requires_independent_receipt(self):
        self.invoke("during", 72)
        self.assertTrue(self.invoke("resume")["unconfirmed"])
        self.assertFalse(self.invoke("bad")["completed"])
        self.assertTrue(self.invoke("lookup")["completed"])
        self.assertEqual(self.invoke("cached")["answer"], "Q9")
        self.assertEqual(len(self.writes.read_text().splitlines()), 1)

    def test_restore_receipt_without_second_dispatch(self):
        self.invoke("after", 73)
        v = self.invoke("resume")
        self.assertTrue(v["completed"])
        self.assertEqual(len(v["attempts"]), 1)
        self.assertEqual(self.invoke("cached")["attempts"], [])
        self.assertEqual(len(self.writes.read_text().splitlines()), 1)

    def test_concurrent_workers(self):
        workers = [self.launch("race") for _ in range(6)]
        results = []
        for p in workers:
            out, err = p.communicate(timeout=30)
            self.assertEqual(p.returncode, 0, err)
            results.append(json.loads(out))
        self.assertTrue(any(v["completed"] for v in results))
        self.assertEqual(len(self.writes.read_text().splitlines()), 1)
        self.assertTrue(self.invoke("cached")["completed"])

    def test_mismatched_revision_or_corrupt_state(self):
        self.assertTrue(self.invoke("normal")["completed"])
        self.assertTrue(self.invoke("changed")["unconfirmed"])
        db = sqlite3.connect(self.path / "journal.db")
        with db:
            db.execute("UPDATE verified_runs SET body='{}'")
        db.close()
        self.assertFalse(self.invoke("resume")["completed"])
        self.assertEqual(len(self.writes.read_text().splitlines()), 1)

    def test_dsh_pending_and_changed_files_never_relaunch(self):
        from harness_headless import run_headless
        from harness_policy import InvalidTurn, digest
        from unittest.mock import patch
        root = self.path / "dsh"
        journal = Journal(self.path / "db", "session", "v1")
        initial = {"a": b"old"}
        state = journal.load("edit", [str(root), "cli", "xml", False, False, False, None,
                                      {"a": digest(initial["a"])}], [])
        state = journal.save(state, pending={"session": "started"})
        args = ("cli", root, 12345, initial, "edit", "xml", lambda f: f["a"] == b"new")
        with patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(InvalidTurn, "unconfirmed"):
                run_headless(*args, journal=journal)
            box = root / "workspace"
            box.mkdir(parents=True)
            (box / "a").write_bytes(b"new")
            journal.save(state, pending=None, answer=dict(files={"a": digest(b"new")}, worker=None))
            self.assertTrue(run_headless(*args, journal=journal)["recovered"])
            (box / "a").write_bytes(b"external change")
            with self.assertRaisesRegex(InvalidTurn, "no longer verified"):
                run_headless(*args, journal=journal)
            popen.assert_not_called()

    def test_missing_resume_database_fails_closed(self):
        self.assertTrue(self.invoke("resume")["unconfirmed"])
        self.assertFalse(self.writes.exists())


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(worker(Path(sys.argv[1]), sys.argv[2])))
    else:
        unittest.main()
