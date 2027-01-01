"""Offline tests for DSH's two-phase tool handoff."""
import json
import unittest

from pathlib import Path
import tempfile

from harness_headless import run_headless, stream
from harness_policy import HarnessPolicy, InvalidTurn

TOOLS = [dict(type="function", function=dict(name=name, description=name, parameters={
    "properties": {k: {"type": "string"} for k in ("file_path", "old_string", "new_string")}}))
    for name in ("read", "edit", "write")]


def call(cid, name, path, **kw):
    return dict(id=cid, type="function", function=dict(
        name=name, arguments=json.dumps(dict(file_path=path, **kw))))


def receipt(i, text):
    return dict(role="tool", tool_call_id=i, content=text)


def reading(i, text):
    return receipt(i, f"<content>\n1: {text}\n\n(End of file - total 1 lines)\n</content>")


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.files = {"a": b"A\n", "b": b"B\n"}
        self.queue = []
        self.requests = []
        self.policy = HarnessPolicy(self.files, self.files.__getitem__,
                                    lambda f: f["a"] == b"C\n", "json", self.generate)

    def generate(self, body):
        self.requests.append(body)
        calls = self.queue.pop(0)
        return 200, dict(id="reply", model="test", choices=[
            dict(finish_reason="tool_calls", message=dict(tool_calls=calls))])

    def send(self, calls, messages=()):
        self.queue.append(calls)
        return self.policy.respond(dict(messages=messages, tools=TOOLS))

    def test_read_edit_read_then_local_stop(self):
        self.send([call("a", "read", "a"), call("b", "read", "b")])
        first = self.requests[0]
        self.assertEqual(first["tool_choice"]["function"]["name"], "read")
        self.assertEqual([x["function"]["name"] for x in first["tools"]], ["read", "edit"])
        self.send([call("c", "edit", "a", old_string="A", new_string="C")],
                  [reading("b", "B"), reading("a", "A")])
        self.assertEqual(self.requests[-1]["tool_choice"], "auto")
        self.files["a"] = b"C\n"
        self.send([call("d", "read", "a")], [receipt("c", "written")])
        self.assertIsNone(self.send([], [reading("d", "C")]))
        self.assertTrue(self.policy.completed)
        self.assertEqual(len(self.requests), 3)
        self.assertIn(b"[local verifier]", b"".join(stream(None)))

    def test_incomplete_read_receipt_never_authorizes_write(self):
        self.send([call("a", "read", "a")])
        with self.assertRaises(InvalidTurn):
            self.send([], [receipt("a", "access denied")])
        self.assertEqual(len(self.requests), 1)

    def test_stale_read_rejected(self):
        self.send([call("a", "read", "a")])
        self.files["a"] = b"concurrent"
        with self.assertRaises(InvalidTurn):
            self.send([], [reading("a", "A")])

    def test_partial_batch_has_no_read_permit(self):
        self.send([call("1", "read", "a"), call("2", "read", "b")])
        with self.assertRaisesRegex(InvalidTurn, "incomplete read"):
            self.send([], [reading("1", "A"), receipt("2", "truncated")])
        self.assertFalse(self.policy.reads)
        self.assertFalse(self.policy.receipts)
        self.assertEqual(len(self.requests), 1)

    def test_tool_ids_cannot_be_reused(self):
        self.send([call("1", "read", "a")])
        with self.assertRaisesRegex(InvalidTurn, "replayed"):
            self.send([call("1", "read", "b")], [reading("1", "A")])

    def test_missing_or_duplicate_receipt_id(self):
        self.send([call("1", "read", "a"), call("2", "read", "b")])
        for receipts in ([reading("1", "A")], [reading("1", "A"), reading("1", "B")]):
            with self.assertRaises(InvalidTurn):
                self.send([], receipts)
            self.assertFalse(self.policy.reads)

    def test_headless_task_and_verified_content_only(self):
        self.policy.task = "edit a"
        messages = [dict(role="user", content=[dict(type="text", text="edit a")]),
                    dict(role="user", content="session reminder")]
        self.send([call("1", "read", "a")], messages)
        messages.append(reading("1", "A"))
        self.send([call("2", "read", "b")], messages)
        body = self.requests[-1]
        self.assertEqual(body["messages"][1], dict(role="user", content="edit a"))
        self.assertNotIn("session reminder", str(body))
        self.assertEqual(self.policy.receipts["1"], dict(ok=True, content="A\n"))
        self.assertEqual(json.loads(body["messages"][-1]["content"]), dict(file_path="a", content="A\n"))
        for t in body["tools"]:
            schema = t["function"]["parameters"]
            self.assertEqual(schema["properties"]["file_path"]["enum"], ["a", "b"])
            self.assertFalse(schema["additionalProperties"])

    def test_reject_task_substitution(self):
        self.policy.task = "edit a"
        with self.assertRaisesRegex(InvalidTurn, "unexpected task"):
            self.send([], [dict(role="user", content="edit b")])
        self.assertFalse(self.requests)

    def test_no_existing_root_or_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            with self.assertRaises(FileExistsError):
                run_headless("unused", root, 1234, self.files, "test", "xml", None)
            with self.assertRaises(ValueError):
                run_headless("unused", root / "run", 1234, {"../outside": b"x"}, "test", "xml", None)
            self.assertFalse((root / "run" / "outside").exists())

    def test_sse_preserves_batch_ids_and_order(self):
        reply = self.send([call("1", "read", "b"), call("2", "read", "a")])
        first, end, done = stream(reply)
        delta = json.loads(first[6:])["choices"][0]["delta"]
        self.assertEqual([(c["index"], c["id"]) for c in delta["tool_calls"]], [(0, "1"), (1, "2")])
        self.assertEqual(json.loads(end[6:])["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(done, b"data: [DONE]\n\n")

    def test_plain_final_after_read_cannot_certify_edit(self):
        self.send([call("1", "read", "a")])
        reply = dict(id="r", model="m", choices=[dict(finish_reason="stop",
                                                       message=dict(content="DONE"))])
        self.policy.generate = lambda _: (200, reply)
        with self.assertRaisesRegex(InvalidTurn, "^unverified_final$"):
            self.send([], [reading("1", "A")])
        self.assertEqual(self.policy.stop_reason, "unverified_final")
        self.assertFalse(self.policy.diagnostic["dispatched"])
        self.assertFalse(self.policy.completed)
        self.assertEqual(self.files["a"], b"A\n")
        self.assertFalse(self.policy.pending)

    def test_api_deletion_block_has_no_retry(self):
        self.policy.generate = lambda _: (502, {"error": {"code": "invalid_tool_call",
                                                           "details": {"keyword": "emptyReplacement"}}})
        with self.assertRaisesRegex(InvalidTurn, "emptyReplacement"):
            self.send([])
        self.assertEqual(len(self.policy.requests), 1)
        self.assertFalse(self.policy.pending)

    def test_incomplete_sse_input_never_handed_off(self):
        msg = dict(tool_calls=[call("1", "read", "a")])
        self.policy.generate = lambda _: (200, dict(id="r", choices=[dict(finish_reason="length", message=msg)]))
        with self.assertRaisesRegex(InvalidTurn, "incomplete response"):
            self.send([])
        self.assertFalse(self.policy.pending)

    def test_unsafe_native_turns(self):
        for calls in ([call("a", "read", "a"), call("b", "edit", "b", old_string="B", new_string="C")],
                      [call("a", "write", "a")], [call("a", "read", "../a")],
                      [call("a", "read", "a", sandbox_permissions="workspace-write")],
                      [call("a", "edit", "a", old_string="A", new_string="C")]):
            with self.assertRaises(InvalidTurn):
                self.send(calls)
            self.assertFalse(self.policy.pending)

    def test_empty_and_mass_replace_rejected(self):
        self.send([call("1", "read", "a")])
        with self.assertRaises(InvalidTurn):
            self.send([call("2", "edit", "a", old_string="A", new_string="")], [reading("1", "A")])
        with self.assertRaises(InvalidTurn):
            self.send([call("3", "edit", "a", old_string="A", new_string="X", replace_all=True)])

    def test_no_trust_in_claimed_native_write(self):
        self.send([call("1", "read", "a")])
        self.send([call("2", "edit", "a", old_string="A", new_string="X")], [reading("1", "A")])
        with self.assertRaises(InvalidTurn):
            self.send([], [receipt("2", "success")])

    def test_reversed_edit_is_never_forwarded(self):
        self.send([call("1", "read", "a")])
        self.send([call("2", "edit", "a", old_string="A", new_string="X")], [reading("1", "A")])
        self.files["a"] = b"X\n"
        self.send([call("3", "read", "a")], [receipt("2", "written")])
        with self.assertRaisesRegex(InvalidTurn, "write_oscillation"):
            self.send([call("4", "edit", "a", old_string="X", new_string="A")], [reading("3", "X")])


if __name__ == "__main__":
    unittest.main()
