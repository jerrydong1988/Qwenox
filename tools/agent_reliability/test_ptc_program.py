"""Regressions for PTC programs authored directly by the model."""
import json
import unittest

from harness_policy import HarnessPolicy
from ptc_program import direct_tools, inspect_calls, instruction, parse_program
from read_policy import InvalidTurn
from test_harness_policy import reading, receipt


def program(code, cid="a", **fields):
    args = dict(description="Read the requested fixture", code=code)
    args.update(fields)
    return dict(id=cid, type="function", function=dict(name="run_code", arguments=json.dumps(args)))


READ = "inspect(await tools.read({file_path:'a'}));"
EDIT = "inspect(await tools.edit({file_path:'a',old_string:'old',new_string:'new'}));"


class GrammarTests(unittest.TestCase):
    def test_read(self):
        for text in [READ, ' inspect ( await tools.read({"file_path": "a",}) ) ',
                     "inspect(await tools.read({'file_path':'a'}))"]:
            self.assertEqual(parse_program(text), ("read", dict(file_path="a")))

    def test_unicode_and_escaped_literals(self):
        original = {"file_path": "src/价格 计算.py", "old_string": "x='1'\n", "new_string": 'x="D:\\path"\n'}
        text = "inspect(await tools.edit(" + json.dumps(original, ensure_ascii=False) + "));"
        self.assertEqual(parse_program(text), ("edit", original))
        s = r"inspect(await tools.edit({file_path:'a',old_string:'don\'t',new_string:'yes'}));"
        self.assertEqual(parse_program(s)[1]["old_string"], "don't")

    def test_code_inside_a_string_stays_data(self):
        data = "a'})); other(); //"
        text = "inspect(await tools.read(" + json.dumps({"file_path": data}) + "));"
        self.assertEqual(parse_program(text)[1]["file_path"], data)

    def test_reject_non_literal_or_uninspected_program(self):
        for text in [READ+READ, "other();" + READ, READ+"/* comment */", READ+" //",
                     READ.replace("inspect", "return"), READ.replace("read", "write"),
                     READ.replace("tools.read", "other.read"), READ.replace("await tools", "awaittools"),
                     READ.replace("'a'", "path"), READ.replace("'a'", "'a'+'b'"),
                     READ.replace("'a'", "read()"), READ.replace("'a'", chr(96)+"a"+chr(96)),
                     READ.replace("'a'", "null"), READ.replace("'a'", "['a']"),
                     READ.replace("'a'", '"a\nb"'), READ.replace("'a'", r"'\x61'"),
                     READ.replace("'a'", r"'\u0061'"), READ[:-2], READ+"x"*17000, None]:
            with self.subTest(text=str(text)[:90]), self.assertRaises(InvalidTurn):
                parse_program(text)

    def test_only_permitted_fields(self):
        for text in [READ.replace("'a'", "'a',file_path:'a'"), READ.replace("'a'", "'a',limit:'2'"),
                     EDIT.replace("'old'", "''"), EDIT.replace("'new'", "''"),
                     EDIT.replace("'new'", "'new',replace_all:'yes'"),
                     EDIT.replace("'new'", "'new',sandbox_permissions:'workspace-write'")]:
            with self.assertRaises(InvalidTurn):
                parse_program(text)

    def test_outer_object(self):
        for args in [{}, {"code": READ}, {"description": "x"}, {"description": " ", "code": READ},
                     {"description": 1, "code": READ}, {"description": "x", "code": READ, "timeoutMs": 5},
                     {"code": READ, "description": "x", "sandbox_permissions": "workspace-write"}]:
            c = program(READ)
            c["function"]["arguments"] = json.dumps(args)
            with self.assertRaises(InvalidTurn):
                inspect_calls([c])

    def test_duplicate_keys_and_bad_envelopes(self):
        c = program(READ)
        raw = c["function"]["arguments"]
        for arg in [raw[:-1]+',"code":"other"}', raw[:-1]+',"description":"other"}', "null", "{", "NaN"]:
            c["function"]["arguments"] = arg
            with self.assertRaises(InvalidTurn):
                inspect_calls([c])
        for batch in [[], [program(READ)]*5, [None], [{"type": "custom"}]]:
            with self.assertRaises(InvalidTurn):
                inspect_calls(batch)


class DirectTests(unittest.TestCase):
    def setUp(self):
        self.files = {"a": b"old\n", "b": b"second\n"}
        self.sent = []
        self.messages = [dict(role="system", content="tools.read: tools.edit:"),
                         dict(role="user", content="edit a")]
        self.guard = HarnessPolicy(self.files, self.files.__getitem__, lambda f: f["a"] == b"new\n",
                                   "json", self.generate, direct_ptc=True, task="edit a")

    def generate(self, body):
        self.sent.append(body)
        return 200, dict(id="reply", choices=[dict(finish_reason="tool_calls",
                                                     message=dict(role="assistant", tool_calls=self.calls))])

    def send(self, calls, extra=()):
        self.calls = calls
        self.messages.extend(extra)
        reply = self.guard.respond(dict(tools=direct_tools(), messages=self.messages))
        if reply:
            self.messages.append(reply["choices"][0]["message"])
            return self.messages[-1]["tool_calls"]

    def test_original_program_and_ids_survive_all_turns(self):
        batch = [program(READ), program(READ.replace("'a'", "'b'"), "b")]
        before = json.dumps(batch)
        self.assertEqual(json.dumps(self.send(batch)), before)
        self.assertEqual(self.sent[0]["tools"], direct_tools())
        self.assertTrue(self.sent[0]["strict_tool_validation"])
        self.assertEqual(self.sent[0]["tool_choice"]["function"]["name"], "run_code")
        edit = program(EDIT, "c")
        self.assertEqual(self.send([edit], [reading("b", "second"), reading("a", "old")]), [edit])
        self.assertEqual(self.sent[-1]["messages"][2]["tool_calls"], batch)
        self.files["a"] = b"new\n"
        self.send([program(READ, "d")], [receipt("c", "written")])
        self.assertIsNone(self.send([], [reading("d", "new")]))
        self.assertEqual(len(self.sent), 3)
        self.assertTrue(self.guard.completed)

    def test_direct_prompt_keeps_single_statement_contract(self):
        for fmt in ("xml", "json"):
            rules = instruction(fmt)
            self.assertIn("每一轮只调用一次 run_code", rules)
            self.assertIn("不得合并多条语句", rules)
            self.assertIn("禁止提权或删除", rules)
            with self.assertRaises(InvalidTurn):
                parse_program(READ + "\\n" + READ)

    def test_explicit_automatic_selection(self):
        self.guard.first_run_code = False
        self.send([program(READ)])
        self.assertEqual(self.sent[0]["tool_choice"], "auto")

    def test_named_first_turn_only(self):
        self.guard.first_run_code = True
        self.send([program(READ)])
        self.assertEqual(self.sent[0]["tool_choice"]["function"]["name"], "run_code")
        self.send([program(EDIT, "b")], [reading("a", "old")])
        self.assertEqual(self.sent[1]["tool_choice"], "auto")

    def test_batch_rejection_is_atomic(self):
        for second in [program(EDIT, "b"), program(READ, "b"), program(READ.replace("'a'", "'../b'"), "b"),
                       program(READ.replace("'a'", "'b'"), "a"), program(READ + READ, "b")]:
            with self.assertRaises(InvalidTurn):
                self.send([program(READ), second])
            self.assertFalse(self.guard.pending)
            self.assertFalse(self.guard.issued)
            self.assertFalse(self.guard.ids)

    def test_cannot_edit_without_current_read(self):
        with self.assertRaises(InvalidTurn):
            self.send([program(EDIT)])
        self.send([program(READ)])
        self.files["a"] = b"changed"
        with self.assertRaises(InvalidTurn):
            self.send([program(EDIT, "b")], [reading("a", "old")])
        self.assertFalse(self.guard.reads)

    def test_read_receipt_does_not_authorize_deletion(self):
        self.send([program(READ)])
        with self.assertRaises(InvalidTurn):
            self.send([program(EDIT.replace("'new'", "''"), "b")], [reading("a", "old")])
        self.assertFalse(self.guard.pending)

    def test_missing_nonempty_old_text_can_be_regenerated_once(self):
        self.send([program(READ)])
        self.messages.append(reading("a", "old"))
        first = program(EDIT.replace("'old'", "'other'"), "miss")
        valid = program(EDIT, "corrected")
        queue = iter([[first], [valid]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([]), [valid])
        self.assertEqual(self.guard.requests[-2]["rejected"], "old_string_not_found")
        self.assertNotIn("miss", self.guard.issued)
        self.assertEqual(self.guard.pending[0][0], "corrected")
        self.assertEqual(self.guard.recovery.used, 1)
        self.assertEqual(self.files["a"], b"old\n")

    def test_replay_after_readback_is_terminal_even_when_old_text_is_gone(self):
        self.send([program(READ)])
        self.send([program(EDIT, "first")], [reading("a", "old")])
        self.files["a"] = b"new\n"
        self.send([program(READ, "again")], [receipt("first", "written")])
        with self.assertRaisesRegex(InvalidTurn, "^duplicate_write$"):
            self.send([program(EDIT, "replay")], [reading("again", "new")])
        self.assertFalse(self.guard.pending)
        self.assertNotIn("replay", self.guard.issued)
        self.assertEqual(self.guard.recovery.used, 0)
        self.assertEqual(len(self.sent), 4)
        self.assertFalse(self.guard.completed)

    def test_replay_without_readback_does_not_request_repair(self):
        self.send([program(READ)])
        self.send([program(EDIT, "first")], [reading("a", "old")])
        self.files["a"] = b"new\n"
        with self.assertRaisesRegex(InvalidTurn, "^duplicate_write$"):
            self.send([program(EDIT, "replay")], [receipt("first", "written")])
        self.assertEqual(self.guard.recovery.used, 0)
        self.assertFalse(self.guard.pending)

    def test_external_version_does_not_inherit_replay_identity(self):
        self.send([program(READ)])
        self.send([program(EDIT, "first")], [reading("a", "old")])
        self.files["a"] = b"new\n"
        self.send([program(READ, "again")], [receipt("first", "written")])
        self.guard._settle([reading("again", "new")])
        self.files["a"] = b"old in a different revision\n"
        with self.assertRaisesRegex(InvalidTurn, "^read required$"):
            self.send([program(EDIT, "stale")])
        self.assertFalse(self.guard.pending)

    def test_repeated_missing_text_stops_without_any_dispatch(self):
        self.send([program(READ)])
        bad = EDIT.replace("'old'", "'absent'")

        def gen(body):
            self.calls = [program(bad, "miss-" + str(len(self.sent)))]
            return self.generate(body)

        self.guard.generate = gen
        with self.assertRaisesRegex(InvalidTurn, "old_string_not_found"):
            self.send([], [reading("a", "old")])
        self.assertEqual(len(self.sent), 3)
        self.assertFalse(self.guard.pending)
        self.assertEqual(set(self.guard.issued), {"a"})

    def test_ambiguous_match_is_not_retried(self):
        self.files["a"] = b"old old\n"
        self.send([program(READ)])
        with self.assertRaisesRegex(InvalidTurn, "^ambiguous_edit$"):
            self.send([program(EDIT, "b")], [reading("a", "old old")])
        self.assertEqual(self.guard.stop_reason, "ambiguous_edit")
        self.assertFalse(self.guard.completed)
        self.assertNotIn("b", self.guard.issued)
        with self.assertRaisesRegex(InvalidTurn, "session closed"):
            self.send([program(READ, "c")])
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.guard.recovery.used, 0)
        self.assertFalse(self.guard.pending)

    def test_model_refusal_is_not_a_verified_match_count(self):
        self.send([program(READ)])
        with self.assertRaisesRegex(InvalidTurn, "model_reported_ambiguity"):
            self.send([program("inspect('AMBIGUOUS');", "b")], [reading("a", "old")])
        self.assertFalse(self.guard.diagnostic["dispatched"])
        self.assertNotIn("minimum_matches", self.guard.diagnostic)
        self.assertFalse(self.guard.completed or self.guard.pending)
        self.assertEqual(set(self.guard.issued), {"a"})
        self.assertEqual(self.guard.recovery.used, 0)
        with self.assertRaisesRegex(InvalidTurn, "session closed"):
            self.send([program(READ, "c")])
        self.assertEqual(len(self.sent), 2)

    def test_refusal_cannot_hide_an_operation_or_skip_read(self):
        marker = "inspect('AMBIGUOUS');"
        with self.assertRaisesRegex(InvalidTurn, "unexpected diagnostic"):
            self.send([program(marker)])
        self.assertIsNone(self.guard.diagnostic)
        for calls in ([program(marker + READ)], [program(READ), program(marker, "b")],
                      [program("inspect('AMBIGUOUS' + '');")]):
            with self.assertRaises(InvalidTurn):
                self.send(calls)
            self.assertFalse(self.guard.issued or self.guard.pending or self.guard.diagnostic)

    def test_two_valid_edits_blocked_before_regeneration(self):
        self.send([program(READ), program(READ.replace("'a'", "'b'"), "b")])
        self.messages.extend([reading("a", "old"), reading("b", "second")])
        next_call = program(EDIT, "fresh")
        queue = iter([[program(EDIT, "e1"), program(EDIT.replace("'a'", "'b'").replace(
            "'old'", "'second'"), "e2")], [next_call]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([]), [next_call])
        self.assertEqual(self.guard.requests[-2]["rejected"], "multiple_edits")
        self.assertEqual(set(self.guard.issued), {"a", "b", "fresh"})
        self.assertEqual([p[0] for p in self.guard.pending], ["fresh"])

    def test_edit_after_edit_still_requires_fresh_read(self):
        self.send([program(READ)])
        self.send([program(EDIT, "b")], [reading("a", "old")])
        self.files["a"] = b"new\n"
        retry = program(READ, "fresh")
        queue = iter([[program(EDIT.replace("'new'", "'next'").replace("'old'", "'new'"), "miss")], [retry]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([], [receipt("b", "written")]), [retry])
        self.assertEqual(self.guard.requests[-2]["rejected"], "read_after_edit")
        self.assertNotIn("a", self.guard.reads)
        self.assertNotIn("miss", self.guard.issued)

    def test_quoted_source_roundtrip_through_both_string_layers(self):
        for value in ["f'host:{port}'", 'a = "b"', "C:\\src\\'quoted'", "x\\n\n\tend",
                      "x'})); other(); //", '端口 "a" = 2']:
            with self.subTest(value=value):
                args = dict(file_path="a", old_string=value, new_string=value + "!")
                code = "inspect(await tools.edit(" + json.dumps(args, ensure_ascii=False) + "));"
                view, = inspect_calls([program(code)])
                self.assertEqual(json.loads(view["function"]["arguments"]), args)

    def test_wrong_closer_is_discarded_not_rewritten(self):
        self.send([program(READ)])
        malformed = EDIT.replace("}));", "}});")
        queue = iter([[program(malformed, "bad")], [program(EDIT, "fresh")]])
        def gen(body):
            self.calls = next(queue)
            return self.generate(body)
        self.guard.generate = gen
        out = self.send([], [reading("a", "old")])
        self.assertEqual(out, [program(EDIT, "fresh")])
        self.assertNotIn(malformed, str(self.sent[-1]))
        self.assertNotIn("bad", self.guard.issued)
        self.assertIn("bad", self.guard.ids)
        self.assertEqual(self.guard.requests[-2]["rejected"], "mismatched edit delimiters")
        self.assertEqual(self.guard.recovery.used, 1)
        self.assertEqual(self.guard.pending[0][0], "fresh")

    def test_trailing_program_and_empty_replacement_are_terminal(self):
        self.send([program(READ)])
        self.messages.append(reading("a", "old"))
        malformed = EDIT.replace("}));", "}});")
        for code in (malformed + READ, malformed + "//", malformed.replace("'new'", "''"),
                     EDIT + "other();", EDIT.replace("'old'", r"'\x61'")):
            with self.subTest(code=code), self.assertRaises(InvalidTurn):
                self.send([program(code, "x")])
            self.assertFalse(self.guard.pending)
            self.assertEqual(self.guard.recovery.used, 0)

    def test_framing_recovery_keeps_budget_and_discards_bad_output(self):
        def fail(body):
            self.sent.append(body)
            return 502, dict(error=dict(code="invalid_tool_call",message="private rejected program",
                                        details=dict(keyword="framing")))
        self.guard.generate = fail
        with self.assertRaises(InvalidTurn):
            self.send([])
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.guard.recovery.used, 1)
        self.assertIn("一个文件", self.sent[1]["messages"][-1]["content"])
        self.assertNotIn("private rejected program", str(self.sent[1]))
        self.assertTrue(self.sent[1]["strict_tool_validation"])
        self.assertFalse(self.guard.issued or self.guard.pending)

    def test_framing_after_read_preserves_the_task(self):
        self.send([program(READ)])
        def gen(body):
            if len(self.sent) == 1:
                self.sent.append(body)
                return 502, dict(error=dict(code="invalid_tool_call",message="untrusted",
                                            details=dict(keyword="framing")))
            return self.generate(body)
        self.guard.generate = gen
        retry = program(EDIT, "fresh")
        self.assertEqual(self.send([retry], [reading("a", "old")]), [retry])
        self.assertIn("若需编辑", self.sent[-1]["messages"][-1]["content"])
        self.assertNotIn("untrusted", str(self.sent[-1]))
        self.assertEqual(self.guard.recovery.used, 1)

    def test_missing_quote_is_never_repaired_by_host(self):
        self.send([program(READ)])
        self.messages.append(reading("a", "old"))
        malformed = program(EDIT.replace("'new'", "'new"), "malformed")
        regenerated = program(EDIT.replace("'new'", "'revised'"), "regenerated")
        queue = iter([[malformed], [regenerated]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([]), [regenerated])
        self.assertNotIn("malformed", self.guard.issued)
        self.assertEqual(self.guard.requests[-2]["rejected"], "unterminated string")
        self.assertEqual(self.guard.recovery.used, 1)

    def test_named_schema_error_can_regenerate_whole_envelope(self):
        self.guard.first_run_code = None
        def gen(body):
            if not self.sent:
                self.sent.append(body)
                return 502, dict(error=dict(code="invalid_tool_call", message="Unexpected field",
                                            details=dict(keyword="additionalProperties")))
            return self.generate(body)

        self.guard.generate = gen
        regenerated = program(READ, "fresh")
        self.assertEqual(self.send([regenerated]), [regenerated])
        self.assertEqual(self.sent[0]["tool_choice"]["function"]["name"], "run_code")
        self.assertEqual(self.sent[1]["tool_choice"], "auto")
        self.assertEqual(self.sent[0]["tools"], self.sent[1]["tools"])
        self.assertFalse(self.sent[1]["tools"][0]["function"]["parameters"]["additionalProperties"])
        self.assertTrue(self.sent[1]["strict_tool_validation"])
        self.assertEqual(self.guard.recovery.used, 1)

    def test_raw_line_break_does_not_get_silently_escaped(self):
        self.send([program(READ)])
        self.messages.append(reading("a", "old"))
        bad = program(EDIT.replace("'new'", "'new\nline'"), "bad")
        corrected = program(EDIT.replace("'new'", r"'new\nline'"), "ok")
        queue = iter([[bad], [corrected]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([]), [corrected])
        self.assertNotIn("bad", self.guard.issued)
        self.assertEqual(self.guard.requests[-2]["rejected"], "unescaped line break")
        self.assertEqual(self.files["a"], b"old\n")

    def test_read_and_valid_edit_have_no_partial_effect(self):
        self.send([program(READ)])
        self.messages.append(reading("a", "old"))
        second = READ.replace("'a'", "'b'")
        fresh = program(second, "fresh")
        queue = iter([[program(second, "b"), program(EDIT, "e")], [fresh]])

        def gen(body):
            self.calls = next(queue)
            return self.generate(body)

        self.guard.generate = gen
        self.assertEqual(self.send([]), [fresh])
        self.assertEqual(self.guard.requests[-2]["rejected"], "mixed_batch")
        self.assertEqual(self.files["a"], b"old\n")
        self.assertEqual(set(self.guard.issued), {"a", "fresh"})
        self.assertEqual(self.guard.pending[0][1], "read")

    def test_registry_shape(self):
        self.messages[0]["content"] = "tools.read:"
        with self.assertRaises(InvalidTurn):
            self.send([program(READ)])
        self.assertFalse(self.sent)


if __name__ == "__main__":
    unittest.main()
