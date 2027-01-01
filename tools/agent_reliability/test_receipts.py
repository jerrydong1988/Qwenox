"""Receipt validation at the model handoff and CLI completion boundaries."""
import json
from pathlib import Path
import unittest

from harness_headless import check_events, VERIFIED
from harness_policy import HarnessPolicy, InvalidTurn, digest
from test_harness_policy import call, reading, receipt, TOOLS
from test_ptc_program import program
from ptc_program import direct_tools


class Receipts(unittest.TestCase):
    def staged(self, fmt="xml", mode="native"):
        files = {"a": b"old\n"}
        replies = []
        def generate(_):
            return 200, dict(id="response", model="test", choices=[
                dict(finish_reason="tool_calls", message=dict(role="assistant", tool_calls=[replies.pop(0)]))])
        policy = HarnessPolicy(files, files.__getitem__, lambda data: data["a"] == b"new\n",
                               fmt, generate, ptc=mode == "translated", direct_ptc=mode == "direct", task="edit a")
        messages = [dict(role="system", content="tools.read: tools.edit:"), dict(role="user", content="edit a")]
        def send(cid, name, **args):
            if mode == "direct":
                code = "inspect(await tools." + name + "(" + json.dumps(dict(file_path="a", **args)) + "));"
                replies.append(program(code, cid))
            else:
                replies.append(call(cid, name, "a", **args))
            result = policy.respond(dict(messages=messages, tools=TOOLS if mode == "native" else direct_tools()))
            messages.append(result["choices"][0]["message"])
        send("r", "read")
        messages.append(reading("r", "old"))
        send("w", "edit", old_string="old", new_string="new")
        files["a"] = b"new\n"
        return policy, messages

    def test_changed_bytes_do_not_override_negative_receipts(self):
        variants = [
            {"is_error": True}, {"isError": True}, {"ok": False}, {"success": False},
            {"status": "failed"}, {"error": {"message": "failed"}}, {"is_error": "false"},
            {"content": "Error: failed after write"}, {"content": ""}, {"content": " \n"},
            {"tool_call_id": ["w"]}, {"content": None}, {"content": [{"text": "written"}]},
            {"content": "The file other has been updated successfully."},
            {"content": "The file a has been updated successfully.\nError: failed"},
        ]
        for mode in ("native", "translated", "direct"):
            for fmt in ("xml", "json"):
                for change in variants:
                    with self.subTest(mode=mode, fmt=fmt, change=change):
                        policy, messages = self.staged(fmt, mode)
                        messages.append(dict(receipt("w", "written"), **change))
                        with self.assertRaises(InvalidTurn):
                            policy._settle(messages)
                        self.assertFalse(policy.completed)
                        self.assertNotIn("w", policy.receipts)
                        self.assertEqual(len(policy.requests), 2)
                        self.assertTrue(policy.unconfirmed)
                        messages[-1] = receipt("w", "written")
                        with self.assertRaises(InvalidTurn):
                            policy.respond(dict(messages=messages, tools=TOOLS))
                        self.assertEqual(len(policy.requests), 2)

    def test_duplicate_does_not_mask_first_failure(self):
        policy, messages = self.staged()
        with self.assertRaises(InvalidTurn):
            policy._settle(messages + [receipt("w", "Error: failed"), receipt("w", "written")])
        self.assertNotIn("w", policy.receipts)

    def test_error_flag_rejects_entire_read_batch(self):
        p = HarnessPolicy(["a", "b"], lambda _: b"Error: source\n", None, "xml", None)
        p._stage([call("a1", "read", "a"), call("b1", "read", "b")])
        with self.assertRaises(InvalidTurn):
            p._settle([reading("a1", "Error: source"), dict(reading("b1", "Error: source"), isError=True)])
        self.assertFalse(p.reads)
        self.assertFalse(p.receipts)


    def test_workspace_requires_exact_path_and_accepts_host_warning(self):
        for valid in (False, True):
            policy, messages = self.staged()
            policy.workspace = Path("测试 folder")
            result = f"The file {policy.workspace / 'a'} has been updated successfully."
            if valid:
                messages.append(receipt("w", result + "\n\nFile sandbox enforcement is partial on this host."))
                policy._settle(messages)
                self.assertEqual(policy.confirmed["w"], ("edit", digest(result.encode())))
                self.assertFalse(policy.unconfirmed)
            else:
                with self.assertRaises(InvalidTurn):
                    policy._settle(messages + [receipt("w", "written")])

    def test_source_error_text_is_data_but_extra_output_is_not(self):
        for extra in ("", "\nError: failed\n</content>"):
            policy = HarnessPolicy(["a"], lambda _: b"Error: source\n", None, "xml", None)
            policy._stage([call("r", "read", "a")])
            msg = reading("r", "Error: source")
            msg["content"] += extra
            if extra:
                with self.assertRaises(InvalidTurn):
                    policy._settle([msg])
            else:
                policy._settle([msg])
                self.assertIn("a", policy.reads)


class Events(unittest.TestCase):
    def setUp(self):
        self.expected = {"c": ("run_code", digest(b"written"))}
        self.rows = [
            dict(type="session", sessionId="s"),
            dict(type="tool_call", callId="c", tool="run_code"),
            dict(type="tool_result", callId="c", result="written", status="completed"),
            dict(type="status", phase="turn_end", reason=dict(kind="completed")),
            dict(type="final", sessionId="s", text=VERIFIED, reason=dict(kind="completed")),
        ]

    def wire(self, rows):
        return b"\n".join(json.dumps(row).encode() for row in rows)

    def test_result_must_agree_with_provider_and_final(self):
        check_events(self.wire(self.rows), self.expected)
        for idx, change in [
            (1, dict(tool="edit")), (2, dict(status="error")), (2, dict(isError=True)),
            (2, dict(result="Error")), (2, dict(callId="other")), (2, dict(result="\ud800")),
            (3, dict(reason=dict(kind="failed"))), (4, dict(ok=False)),
            (4, dict(sessionId="other")), (4, dict(text="done")),
        ]:
            with self.subTest(idx=idx, change=change):
                rows = self.rows.copy()
                rows[idx] = dict(rows[idx], **change)
                with self.assertRaises(InvalidTurn):
                    check_events(self.wire(rows), self.expected)

    def test_incomplete_duplicate_or_malformed_stream(self):
        rows = self.rows
        raw = self.wire(rows)
        cases = [raw.replace(b'"status": "completed"', b'"status":"error","status":"completed"'),
                 raw + b"\n{}", b"broken\n" + raw, self.wire([rows[0], rows[2], rows[1], *rows[3:]]),
                 self.wire(rows[:2] + [dict(type="error")] + rows[2:])]
        for i in range(len(rows)):
            cases.extend([self.wire(rows[:i] + rows[i+1:]), self.wire(rows[:i+1] + rows[i:])])
        for stream in cases:
            with self.subTest(raw=stream), self.assertRaises(InvalidTurn):
                check_events(stream, self.expected)


if __name__ == "__main__":
    unittest.main()
