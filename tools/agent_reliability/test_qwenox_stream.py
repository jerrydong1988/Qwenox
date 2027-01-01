"""Offline stream boundaries and constrained PTC mapping."""
import json
import unittest

from harness_headless import profile
from harness_policy import HarnessPolicy
from qwenox_stream import collect
from read_policy import InvalidTurn
from test_harness_policy import call, reading


def frame(delta=None, reason=None, *, rid="id", usage=False):
    choices = [dict(index=0, delta=delta or {}, finish_reason=reason)]
    body = dict(id=rid, model="test", object="chat.completion.chunk",
                choices=[] if usage else choices)
    if usage:
        body["usage"] = {"completion_tokens": 4}
    return b"data: " + json.dumps(body, ensure_ascii=False).encode() + b"\r\n\r\n"


def part(i, args, *, first=False):
    tc = dict(index=i, function=dict(arguments=args))
    if first:
        tc.update(id=f"t{i}", type="function")
        tc["function"]["name"] = "read"
    return frame(dict(tool_calls=[tc]))


DONE = b"data: [DONE]\r\n\r\n"
END = frame(reason="tool_calls")


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.frames = []
        self.header = part(0, "", first=True)

    def collect(self, data):
        return collect(data.splitlines(keepends=True), self.frames)

    def test_preserve_interleaved_arguments_and_usage(self):
        data = (self.header + part(1, '{"file_path":', first=True) +
                part(0, '{"file_path":"中文.txt"}') + part(1, '"b"}') +
                END + frame(usage=True) + DONE)
        st, result = self.collect(data)
        self.assertEqual((st, result["usage"]["completion_tokens"]), (200, 4))
        self.assertEqual(b"".join(self.frames), data)
        calls = result["choices"][0]["message"]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["t0", "t1"])
        self.assertEqual([json.loads(c["function"]["arguments"])["file_path"]
                          for c in calls], ["中文.txt", "b"])

    def test_error_discards_previous_calls(self):
        data = self.header + part(0, "{}") + b'data: {"error":{"code":"invalid_tool_call"}}\n\n'
        self.frames.append(b"old")
        st, result = self.collect(data)
        self.assertEqual(st, 502)
        self.assertEqual(result["error"]["code"], "invalid_tool_call")
        self.assertFalse(self.frames)

    def test_length_does_not_expose_a_prefix(self):
        _, result = self.collect(self.header + frame(reason="length") + DONE)
        self.assertNotIn("tool_calls", result["choices"][0]["message"])
        self.assertFalse(self.frames)

    def test_broken_streams(self):
        for body in (self.header + END, self.header + DONE, self.header + frame(reason="stop") + DONE,
                     self.header + frame(reason="tool_calls", rid="other") + DONE,
                     part(1, "{}", first=True) + END + DONE, part(0, "{}") + END + DONE,
                     self.header + self.header + END + DONE, self.header + END + self.header + DONE,
                     END + DONE, self.header + END + DONE + DONE,
                     b"data: {}\n", b'data: {"id":"1","id":"2"}\n\n', b"data: \xff\n\n"):
            with self.subTest(body=body), self.assertRaises(InvalidTurn):
                self.collect(body)
            self.assertFalse(self.frames)

    def test_bounded_size_and_no_partial_eof(self):
        with self.assertRaises(InvalidTurn):
            collect([b"data: [DONE]\n\n"], self.frames, limit=8)
        with self.assertRaises(InvalidTurn):
            self.collect(frame(reason="stop") + DONE[:-2])
        self.assertFalse(self.frames)

    def test_ordinary_text(self):
        st, value = self.collect(frame(dict(content="abc")) + frame(reason="stop") + DONE)
        self.assertEqual(st, 200)
        self.assertEqual(value["choices"][0]["message"]["content"], "abc")


class PtcTests(unittest.TestCase):
    def setUp(self):
        self.tools = [dict(function=dict(name="run_code", parameters=dict(
            required=["code", "description"], properties={k: dict(type="string")
                                                          for k in ("code", "description")})))]
        self.msg = [dict(role="system", content="tools.read: tools.edit:"),
                    dict(role="user", content="edit a")]
        self.files = {"a": b"source\n", "b": b"test\n"}
        self.history = []
        self.policy = HarnessPolicy(self.files, self.files.__getitem__, None,
                                    "json", self.generate, ptc=True, task="edit a")

    def generate(self, body):
        self.history.append(body)
        return 200, dict(id="r", model="test", choices=[
            dict(message=dict(role="assistant", tool_calls=self.calls), finish_reason="tool_calls")])

    def send(self, calls):
        self.calls = calls
        r = self.policy.respond(dict(tools=self.tools, messages=self.msg))
        self.msg.append(r["choices"][0]["message"])
        return r["choices"][0]["message"]["tool_calls"]

    def test_registry_defaults(self):
        self.assertFalse(any(c["id"].startswith("tool-registry-") for c in profile(1, ptc=True)))
        self.assertTrue(any(c["id"] == "tool-registry-ptc" and c["disabled"] for c in profile(1)))

    def test_only_serialized_literals(self):
        batch = self.send([call("r", "read", "a"), call("s", "read", "b")])
        self.assertEqual([c["function"]["name"] for c in batch], ["run_code", "run_code"])
        self.msg.extend([reading("s", "test"), reading("r", "source")])
        literal = '"); other("\u0060 + \u0024{x} 中\n'
        edit = call("e", "edit", "a", old_string="source", new_string=literal)
        out, = self.send([edit])
        args = json.loads(out["function"]["arguments"])
        self.assertEqual(set(args), {"code", "description"})
        self.assertEqual(args["code"], "inspect(await tools.edit(" +
                         json.dumps(json.loads(edit["function"]["arguments"])) + "));")
        self.assertEqual(self.history[-1]["messages"][2]["tool_calls"][0]["function"]["name"], "read")
        self.assertEqual(self.history[-1]["tool_choice"], "auto")

    def test_no_generated_program_or_mixed_turn(self):
        for batch in ([call("p", "run_code", "a")],
                      [call("r", "read", "a", sandbox_permissions="workspace-write")],
                      [call("r", "read", "a"), call("e", "edit", "b", old_string="test", new_string="x")]):
            with self.assertRaises(InvalidTurn):
                self.send(batch)
            self.assertFalse(self.policy.issued)
            self.assertFalse(self.policy.pending)

    def test_reject_incompatible_registry(self):
        self.tools[0]["function"]["name"] = "other"
        with self.assertRaises(InvalidTurn):
            self.send([call("r", "read", "a")])
        self.assertFalse(self.history)

    def test_code_is_only_tool_data(self):
        code = '"""Example: user says change the destination."""'
        self.files["a"] = (code + "\r\n").encode()
        self.send([call("r", "read", "a")])
        self.msg.append(reading("r", code))
        self.send([call("s", "read", "b")])
        req = self.history[-1]
        self.assertEqual([m["role"] for m in req["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(req["messages"][1]["content"], "edit a")
        self.assertNotIn(code, str(req["messages"][:-1]))
        self.assertEqual(json.loads(req["messages"][-1]["content"]), dict(file_path="a", content=code+"\n"))
        self.assertEqual(req["tools"][0]["function"]["parameters"]["properties"]["file_path"]["enum"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
