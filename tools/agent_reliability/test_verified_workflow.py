import json
import unittest
from copy import deepcopy
from verified_workflow import Step, run_verified


def response(content=None, cid=None, name="read", args='{"id":1}'):
    msg = dict(role="assistant", content=content)
    if cid:
        msg["tool_calls"] = [dict(type="function", id=cid, function=dict(name=name, arguments=args))]
    return dict(choices=[dict(message=msg, finish_reason="tool_calls" if cid else "stop")])


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.requests = []
        self.tools = [dict(type="function", function=dict(name=n)) for n in ("read", "commit")]
        self.steps = [
            Step("read", lambda a, r: type(a.get("id")) is int and a == {"id": 1} and not r,
                 lambda a, v, r: v == {"key": "x"}),
            Step("commit", lambda a, r: len(r) == 1 and a == r[0]["result"],
                 lambda a, v, r: v == {"ticket": "T91"})]
        self.read = response("Already completed", "a")
        self.write = response(None, "b", "commit", '{"key":"x"}')
        self.done = response("T91")

    def dispatch(self, cid, name, args):
        self.calls.append(cid)
        data = {"ticket": "T91"} if name == "commit" else {"key": "x"}
        return dict(ok=True, name=name, tool_call_id=cid, result=data)

    def trial(self, turns, dispatcher=None, **kw):
        def generate(req):
            self.requests.append(deepcopy(req))
            req["messages"].clear()
            return turns.pop(0)
        return run_verified("preview", self.tools, self.steps, generate, dispatcher or self.dispatch,
                            lambda log: log[-1]["result"]["ticket"], **kw)

    def test_forged_final_and_skip(self):
        for msg in ('{"tool_call_id":"b","result":"T91"}', "T91", "verified_complete"):
            v = self.trial([response(msg), self.done])
            self.assertEqual(v["reason"], "premature_final")
            self.assertIsNone(v["answer"])
        self.assertFalse(self.trial([self.write])["completed"])
        self.assertFalse(self.calls)

    def test_early_repair_and_history(self):
        v = self.trial([self.read, response("fake receipt"), self.write, self.done])
        self.assertTrue(v["completed"])
        self.assertEqual(self.calls, ["a", "b"])
        self.assertEqual(self.requests[2]["tool_choice"]["function"]["name"], "commit")
        self.assertEqual(self.requests[-1]["tool_choice"], "none")
        text = json.dumps(self.requests[-1])
        self.assertNotIn("fake receipt", text)
        self.assertNotIn("Already completed", text)
        self.assertEqual([m["tool_call_id"] for m in self.requests[-1]["messages"]
                          if m["role"] == "tool"], ["a", "b"])

    def test_wrong_final_only_repairs_answer(self):
        v = self.trial([self.read, self.write, response('{"result":"T91"}'), self.done])
        self.assertEqual(v["answer"], "T91")
        self.assertEqual(self.calls, ["a", "b"])
        self.assertEqual(self.requests[-1]["tool_choice"], "none")
        self.assertNotIn("T91", self.requests[-1]["messages"][-1]["content"])

    def test_no_new_tool_after_last_receipt(self):
        v = self.trial([self.read, self.write, response("wrong"), self.write])
        self.assertFalse(v["completed"])
        self.assertEqual(self.calls, ["a", "b"])
        self.assertEqual(self.trial([self.read, self.write, response("T91! ")],
                                    repairs=0)["reason"], "wrong_final")

    def test_mismatched_dispatch_is_terminal(self):
        for bad in [dict(tool_call_id="a"), dict(name="other"), dict(ok=False), dict(result=None),
                    dict(error="failure"), dict(result={"ticket":"wrong"})]:
            self.calls.clear()
            def wrong(*args):
                data = self.dispatch(*args)
                return data if args[0]=="a" else data | bad
            v = self.trial([self.read, self.write, self.write, self.done], wrong)
            self.assertTrue(v["unconfirmed"])
            self.assertEqual(len(v["receipts"]), 1)
            self.assertEqual(self.calls, ["a", "b"])

    def test_interrupted_write(self):
        def interrupted(*args):
            r = self.dispatch(*args)
            if args[0] == "b":
                raise OSError("private")
            return r
        v = self.trial([self.read, self.write, self.write], interrupted)
        self.assertTrue(v["unconfirmed"])
        self.assertNotIn("private", str(v))
        self.assertEqual(self.calls, ["a", "b"])

    def test_invalid_batch_and_replay(self):
        double = deepcopy(self.read)
        double["choices"][0]["message"]["tool_calls"] *= 2
        for r in [double, response(cid="a", args='{"id":true}'),
                  response(cid="a", args='{"id":1,"id":1}')]:
            self.assertFalse(self.trial([r])["completed"])
        self.assertFalse(self.calls)
        self.write["choices"][0]["message"]["tool_calls"][0]["id"] = "a"
        self.assertFalse(self.trial([self.read, self.write])["completed"])
        self.assertEqual(self.calls, ["a"])

    def test_preflight_only_retry(self):
        def fail(rule):
            return dict(error=dict(code="invalid_tool_call", details=dict(keyword=rule)))
        self.assertFalse(self.trial([fail("emptyReplacement"),self.read])["completed"])
        self.assertFalse(self.calls)
        self.assertTrue(self.trial([fail("framing"),self.read,self.write,self.done])["completed"])
        self.assertEqual(self.calls, ["a","b"])
