"""Offline admission and file-loop regressions."""
import json
import unittest

from edit_guard import EditGuard
from file_agent import run_edit_task
from read_policy import InvalidTurn, admit


def call(path, name="read_file", cid=None, **extra):
    return dict(id=cid or path, type="function",
                function=dict(name=name, arguments=json.dumps(dict(path=path, **extra))))


def message(calls, reason="tool_calls"):
    return 200, {"choices": [{"message": {"tool_calls": calls}, "finish_reason": reason}]}


class ReadBatchTests(unittest.TestCase):
    def setUp(self):
        self.data = {"a": b"A", "b": b"B"}
        self.calls = []
        self.turns = []

    def dispatch(self, name, args):
        self.calls.append((name, args))
        return {"ok": True, "content": self.data[args["path"]].decode()}

    def loop(self, replies, **options):
        def request(body):
            self.turns.append(body)
            return replies.pop(0)
        return run_edit_task(request, model="test", messages=[], targets=self.data, tools=[
            {"function": {"name": "read_file"}}, {"function": {"name": "edit_file"}}],
            dispatch=self.dispatch, snapshot=self.data.__getitem__, verify=None, **options)

    def test_all_rejected_before_any_tool(self):
        for calls in ([call("a"), call("b", "edit_file", old_string="x", new_string="y")],
                      [call("a"), call("../b")], [call("a"), call("b", "delete_file")],
                      [call("a"), call("b", cid="a")], [call("a"), call("a", cid="2")],
                      [call("a"), call("b", offset=4)], [call("a"), {}],
                      [call(str(i)) for i in range(5)]):
            self.assertEqual(self.loop([message(calls)])["finish"], "invalid_batch")
            self.assertEqual(self.calls, [])

    def test_truncated_batch_is_not_a_prefix(self):
        result = self.loop([message([call("a"), call("b")], "length")])
        self.assertEqual(result["finish"], "length")
        self.assertFalse(self.calls)

    def test_reject_ambiguous_arguments(self):
        for s in ['{"path":"b","path":"a"}', '{"path":NaN}', 'null', '{}', '{']:
            c = call("b")
            c["function"]["arguments"] = s
            with self.assertRaises(InvalidTurn):
                admit([call("a"), c], self.data, allow_batch=True)

    def test_order_and_ids(self):
        self.loop([message([call("b"), call("a")]), message([], "stop")], fmt="json")
        self.assertEqual(self.turns[0]["tool_choice"]["function"]["name"], "read_file")
        self.assertEqual(self.turns[1]["tool_choice"], "auto")
        results = self.turns[1]["messages"][1:]
        self.assertEqual([x["tool_call_id"] for x in results], ["b", "a"])
        self.assertEqual([json.loads(x["content"])["content"] for x in results], ["B", "A"])

    def test_single_mode_and_choice_overrides(self):
        for fmt, first_read in [("json", False), ("xml", None)]:
            self.loop([message([call("a"), call("b")])], fmt=fmt,
                      first_read=first_read, allow_read_batch=False)
            self.assertEqual(self.turns[-1]["tool_choice"], "auto")
            self.assertFalse(self.turns[-1]["parallel_tool_calls"])
        self.assertFalse(self.calls)

    def test_never_force_missing_tool(self):
        def request(payload):
            self.assertEqual(payload["tool_choice"], "auto")
            return message([], "stop")
        result = run_edit_task(request, model="test", messages=[], targets=self.data, tools=[],
                               dispatch=self.dispatch, snapshot=self.data.__getitem__, verify=None,
                               fmt="json")
        self.assertFalse(result["success"])

    def test_explicit_xml_first_read_is_preserved(self):
        self.loop([message([call("a")]), message([], "stop")], fmt="xml", first_read=True)
        self.assertEqual(self.turns[0]["tool_choice"]["function"]["name"], "read_file")
        self.assertEqual(self.turns[1]["tool_choice"], "auto")

    def test_no_writes_in_batch_even_after_valid_reads(self):
        writes = [call(k, "edit_file", cid="edit-" + k, old_string=k.upper(), new_string="C")
                  for k in self.data]
        result = self.loop([message([call("a"), call("b")]), message(writes)])
        self.assertEqual(result["finish"], "invalid_batch")
        self.assertEqual([name for name, _ in self.calls], ["read_file", "read_file"])

    def test_first_read_rejected_later_reads_not_dispatched(self):
        def unavailable(name, args):
            self.calls.append(args["path"])
            raise OSError("temporary")
        g = EditGuard(self.data, self.data.__getitem__, unavailable)
        r = g.read_batch(["a", "b"])
        self.assertEqual(self.calls, ["a"])
        self.assertEqual([v["error"] for v in r], ["batch_read_failed"] * 2)

    def test_four_reads_accepted(self):
        calls = [call(str(n)) for n in range(4)]
        self.assertEqual(len(admit(calls, set("0123"), allow_batch=True)), 4)

    def test_second_read_error_revokes_whole_batch(self):
        def fail(name, args):
            if args["path"] == "b":
                return {"error": "busy"}
            return self.dispatch(name, args)
        g = EditGuard(self.data, self.data.__getitem__, fail, lambda _: True)
        g.call("read_file", {"path": "a"})
        self.assertEqual(g.read_batch(["a", "b"]), [{"error": "batch_read_failed",
                          "hint": "本批读取作废，未写入，请逐个重新读取。"}] * 2)
        self.assertIsNone(g.stop_reason)
        self.assertEqual(g.call("edit_file", dict(path="a", old_string="A", new_string="Z"))["error"],
                         "read_required")

    def test_version_change_mid_batch(self):
        def race(name, args):
            if args["path"] == "b":
                self.data["a"] = b"other"
            return self.dispatch(name, args)
        g = EditGuard(self.data, self.data.__getitem__, race, lambda _: True)
        results = g.read_batch(["a", "b"])
        self.assertTrue(all(r["error"] == "version_changed" and "content" not in r for r in results))
        self.assertIsNone(g.stop_reason)

    def test_whole_batch_before_completion(self):
        g = EditGuard(self.data, self.data.__getitem__, self.dispatch, lambda _: True)
        g.read_batch(["a", "b"])
        self.assertEqual(g.stop_reason, "verified_complete")
        self.assertEqual(len(self.calls), 2)
        with self.assertRaises(InvalidTurn):
            g.read_batch(["a", "b"])


if __name__ == "__main__":
    unittest.main()
