"""Offline regressions for read/edit/write invariants; no service or GPU."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_guard import EditGuard, digest
from file_agent import run_edit_task


def read(path="a"):
    return "read_file", dict(path=path)


def edit(old, new, path="a"):
    return "edit_file", dict(path=path, old_string=old, new_string=new)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {key: self.root / key for key in ("a", "b")}
        for f in self.files.values():
            f.write_bytes(b"A")
        self.writes = 0
        self.guard = EditGuard(["a"], self.snapshot, self.apply)

    def snapshot(self, key):
        return self.files[key].read_bytes()

    def apply(self, name, args):
        k = args["path"]
        text = self.snapshot(k).decode()
        if name == "read_file":
            return {"ok": True, "content": text.replace("\r\n", "\n")}
        if not args["new_string"]:
            return {"error": "client_denied"}
        old, new = args["old_string"], args["new_string"]
        if "\r\n" in text:
            new = new.replace("\n", "\r\n")
        self.files[k].write_bytes(text.replace(old, new, 1).encode())
        self.writes += 1
        return {"ok": True}

    def test_duplicate_replay_still_matches_original_inside_replacement(self):
        self.guard.call(*read())
        self.guard.call(*edit("A", "AB"))
        self.assertEqual(self.guard.call(*edit("A", "AB"))["error"], "duplicate_write")
        self.assertEqual(self.writes, 1)
        self.assertEqual(self.snapshot("a"), b"AB")

    def test_noop_without_mutation(self):
        self.guard.call(*read())
        self.assertEqual(self.guard.call(*edit("A", "A"))["error"], "duplicate_write")
        self.assertEqual(self.writes, 0)

    def test_oscillation(self):
        for ch in "BCD":
            self.guard.call(*read())
            self.guard.call(*edit(self.snapshot("a").decode(), ch))
        self.assertEqual(self.writes, 3)
        self.guard.call(*read())
        self.assertEqual(self.guard.call(*edit("D", "B"))["error"], "write_oscillation")
        self.assertEqual(self.snapshot("a"), b"D")
        self.assertIsNone(self.guard.accepted)

    def test_conflict_requires_read(self):
        self.guard.call(*read())
        self.files["a"].write_bytes(b"A!")
        self.assertEqual(self.guard.call(*edit("A", "B"))["error"], "version_changed")
        self.assertEqual(self.guard.call(*edit("A", "B"))["error"], "read_required")
        self.guard.call(*read())
        self.assertTrue(self.guard.call(*edit("A", "B"))["ok"])
        self.assertEqual(self.snapshot("a"), b"B!")

    def test_failed_write_can_retry(self):
        calls = []
        def busy(name, args):
            if name == "edit_file" and not calls:
                calls.append(name)
                return {"error": "write_busy"}
            return self.apply(name, args)
        guard = EditGuard(["a"], self.snapshot, busy)
        guard.call(*read())
        self.assertEqual(guard.call(*edit("A", "B"))["error"], "write_busy")
        self.assertTrue(guard.call(*edit("A", "B"))["ok"])
        self.assertEqual(self.writes, 1)

    def test_uncertain_write_not_retried(self):
        for error in ["exception", "wrong_result", "error_after_write"]:
            self.files["a"].write_bytes(b"A")
            def uncertain(name, args):
                if name == "read_file":
                    return self.apply(name, args)
                self.files["a"].write_bytes(b"?")
                if error == "exception":
                    raise OSError()
                return {"ok": error == "wrong_result"}
            guard = EditGuard(["a"], self.snapshot, uncertain)
            guard.call(*read())
            self.assertEqual(guard.call(*edit("A", "B"))["error"], "write_uncertain")
            self.assertEqual(guard.call(*read())["error"], "task_stopped")

    def test_multiple_files_readback_and_freeze(self):
        guard = EditGuard(["a", "b"], self.snapshot, self.apply,
                          lambda files: all(v == b"B" for v in files.values()))
        for k in ("a", "b"):
            guard.call(*read(k))
            guard.call(*edit("A", "B", k))
            self.assertIsNone(guard.stop_reason)
            guard.call(*read(k))
        self.assertEqual(guard.stop_reason, "verified_complete")
        self.assertEqual(guard.accepted, dict.fromkeys("ab", digest(b"B")))
        self.assertEqual(guard.call(*edit("B", "C"))["error"], "task_stopped")
        self.assertEqual(self.writes, 2)

    def test_external_edit_during_validation(self):
        def verify(files):
            self.files["a"].write_bytes(b"C")
            return True
        guard = EditGuard(["a"], self.snapshot, self.apply, verify)
        guard.call(*read())
        self.assertIsNone(guard.stop_reason)
        self.assertEqual(guard.call(*edit("A", "B"))["error"], "read_required")

    def test_empty_replacement_and_path_still_checked(self):
        self.assertEqual(self.guard.call(*read("../a"))["error"], "path_not_allowed")
        self.guard.call(*read())
        self.assertEqual(self.guard.call(*edit("A", ""))["error"], "client_denied")
        self.assertEqual(self.writes, 0)

    def test_line_endings_and_whitespace(self):
        self.files["a"].write_bytes(b"A\r\nB\r\n")
        self.guard.call(*read())
        self.guard.call(*edit("A", " A\n C"))
        self.assertEqual(self.snapshot("a"), b" A\r\n C\r\nB\r\n")

    def test_verifier_failure_is_not_success(self):
        guard = EditGuard(["a"], self.snapshot, self.apply, lambda _: 1 / 0)
        self.assertEqual(guard.call(*read())["error"], "verification_failed")
        self.assertIsNone(guard.accepted)

    def test_guard_instances_are_independent(self):
        def run(key):
            guard = EditGuard([key], self.snapshot, self.apply)
            guard.call(*read(key))
            return guard.call(*edit("A", "B", key))
        with ThreadPoolExecutor(2) as pool:
            self.assertTrue(all(r["ok"] for r in pool.map(run, ["a", "b"])))

    def loop(self, actions, verify, fmt):
        def request(body):
            self.assertEqual(body["tool_call_format"], fmt)
            action = actions.pop(0)
            if not action:
                return 200, {"choices": [{"finish_reason": "stop", "message": {"content": "DONE"}}]}
            name, args = action
            call = dict(id="id", function=dict(name=name, arguments=json.dumps(args)))
            return 200, {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
        return run_edit_task(request, model="test", messages=[], tools=[], targets=["a"],
                             snapshot=self.snapshot, dispatch=self.apply, verify=verify, fmt=fmt)

    def test_verified_task_stops_before_extra_model_turn(self):
        for fmt in ("xml", "json"):
            self.files["a"].write_bytes(b"A")
            more = [read(), edit("A", "B"), read(), edit("B", "A")]
            outcome = self.loop(more, lambda files: files["a"] == b"B", fmt)
            self.assertTrue(outcome["success"])
            self.assertEqual(more, [edit("B", "A")])

    def test_cycle_is_blocked_even_without_verifier(self):
        result = self.loop([read(), edit("A", "B"), read(), edit("B", "A")], None, "xml")
        self.assertEqual(result["finish"], "write_oscillation")
        self.assertFalse(result["success"])
        self.assertEqual(self.writes, 1)

    def test_untrusted_done(self):
        self.assertFalse(self.loop([read(), None], lambda _: False, "json")["success"])

    def test_updated_second_file_cannot_certify_stale_first(self):
        guard = EditGuard(["a", "b"], self.snapshot, self.apply, lambda _: True)
        guard.call(*read("a"))
        self.files["a"].write_bytes(b"external")
        guard.call(*read("b"))
        self.assertIsNone(guard.stop_reason)
        self.assertEqual(guard.call(*edit("external", "bad"))["error"], "read_required")
        self.assertEqual(self.writes, 0)

    def test_wrong_intermediate_state_can_be_fixed(self):
        result = self.loop([read(), edit("A", "B"), read(), edit("B", "C"), read()],
                           lambda f: f["a"] == b"C", "json")
        self.assertTrue(result["success"])
        self.assertEqual(self.writes, 2)

    def test_task_boundary_resets_history_for_deliberate_rollback(self):
        self.guard.call(*read())
        self.guard.call(*edit("A", "B"))
        rollback = EditGuard(["a"], self.snapshot, self.apply, lambda f: f["a"] == b"A")
        rollback.call(*read())
        self.assertTrue(rollback.call(*edit("B", "A"))["ok"])
        rollback.call(*read())
        self.assertEqual(rollback.stop_reason, "verified_complete")

    def test_truncated_or_batched_edits_never_dispatched(self):
        for reason, count in [("length", 1), ("tool_calls", 2)]:
            name, args = edit("A", "B")
            calls = [dict(id=str(i), function=dict(name=name, arguments=json.dumps(args)))
                     for i in range(count)]
            response = {"choices": [{"message": {"tool_calls": calls}, "finish_reason": reason}]}
            result = run_edit_task(lambda _: (200, response), model="test", messages=[], tools=[],
                                   targets=["a"], snapshot=self.snapshot, dispatch=self.apply,
                                   verify=lambda _: True)
            self.assertFalse(result["success"])
            self.assertEqual(len(result["steps"]), 1)
            self.assertEqual(self.writes, 0)

    def test_already_complete(self):
        result = self.loop([read()], lambda files: files["a"] == b"A", "xml")
        self.assertTrue(result["success"])
        self.assertEqual(self.writes, 0)


if __name__ == "__main__":
    unittest.main()
