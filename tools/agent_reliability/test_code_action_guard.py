"""R14/R23 programming-task controls using the real bounded CPU fixture."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from code_action_guard import CodeActionGuard
import fixture
from test_r14_agent_client_cpu import FakeAPI, c, rec, usage
import test_r14_agent_client_cpu as base


GOOD = (Path(__file__).parent / "selftest_reference_parser.py").read_text(encoding="utf8")
TEST = ("code_action", {"action": "test"})
SUBMIT = ("submit_result", {"result": {"kind": "code", "tests_passed": True, "summary": "fixed"}})


def change(source):
    return "code_action", {"action": "replace", "source": source}


class CodeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=fixture.HOME)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "code"
        fixture.create_run("code", self.work)
        self.guard = CodeActionGuard(self.work)

    def invoke(self, call):
        return self.guard.dispatch(fixture, "code", *call, self.work)

    def prepare(self):
        for resource in ("overview", "parser", "tests"):
            self.invoke(("read_resource", {"resource": resource}))
        self.invoke(TEST)
        self.assertTrue(self.invoke(change(GOOD))["ok"])

    def test_duplicate_has_no_backup_or_write(self):
        result = self.invoke(change(fixture.INITIAL_CODE))
        self.assertEqual(result["error"]["code"], "duplicate_write")
        self.assertFalse(list(self.work.glob("parser-version-*")))

    def test_reverting_to_original_is_blocked(self):
        self.prepare()
        self.invoke(change(fixture.INITIAL_CODE))
        self.assertEqual(self.guard.stop_reason, "write_oscillation")
        self.assertEqual(self.guard.path.read_text(encoding="utf8"), GOOD)
        self.assertEqual(len(list(self.work.glob("parser-version-*"))), 1)

    def test_no_auto_success_without_passing_current_test(self):
        self.prepare()
        self.invoke(SUBMIT)
        self.assertIsNone(self.guard.stop_reason)
        self.invoke(TEST)
        self.guard.path.write_text(GOOD + "\n", encoding="utf8")
        self.invoke(SUBMIT)
        self.assertIsNone(self.guard.stop_reason)

    def test_verified_submission_skips_later_mutation_and_next_request(self):
        actions = [("read_resource", {"resource": r}) for r in ("overview", "parser", "tests")]
        actions += [TEST, change(GOOD), TEST, SUBMIT, change(fixture.INITIAL_CODE)]

        class Scripted(FakeAPI):
            def chat(self, body, path, turn):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError("unexpected generation after submission")
                self.rows.append(rec(self.calls))
                turn["http_wall_s"] = .4
                calls = [dict(id=str(i), type="function",
                              function=dict(name=name, arguments=json.dumps(args)))
                         for i, (name, args) in enumerate(actions)]
                return dict(model="model", message=dict(role="assistant", content="", tool_calls=calls),
                            usage=usage(), finish_reason="tool_calls", first_nonempty_delta_s=.1,
                            first_output_delta_s=.1)

        args = base.LoopTests().args(self.root, scenario="code")
        with patch.object(c, "LocalAPI", Scripted):
            task = c.execute(args)["tasks"][0]
        self.assertEqual(task["finish"], "verified_submission")
        self.assertTrue(task["success"])
        self.assertTrue(task["evaluation"]["checks"]["private_contract_cases_pass"])
        self.assertEqual(len(task["tool_results"]), len(actions) - 1)


if __name__ == "__main__":
    unittest.main()
