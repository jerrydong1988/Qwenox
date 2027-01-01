"""The host and DSH must agree on unique literal start positions."""
from itertools import product
import json
import unittest

from edit_guard import EditGuard, literal_match_count
from harness_policy import HarnessPolicy, InvalidTurn
from ptc_program import inspect_calls
from test_harness_policy import call, reading
from test_ptc_program import program


def words(length):
    for size in range(1, length + 1):
        for letters in product("ab", repeat=size):
            yield "".join(letters)


def ptc(name, **fields):
    args = json.dumps(dict(file_path="a", **fields), ensure_ascii=False)
    return inspect_calls([program(f"inspect(await tools.{name}({args}));", name)])


class LiteralTests(unittest.TestCase):
    def test_short_strings_against_independent_oracle(self):
        # 510 files x 30 patterns. Count by start offset, never by consuming
        # a previous match. Also check which calls could reach each host.
        patterns = {old: ptc("edit", old_string=old, new_string="Z") for old in words(4)}
        read = ptc("read")
        checked = 0
        for src in words(8):
            original = (src + "\n").encode()
            for old, proposed in patterns.items():
                checked += 1
                expected = sum(src.startswith(old, i) for i in range(len(src)))
                key = old.encode()
                self.assertEqual(literal_match_count(original, key), expected, (src, old))
                self.assertEqual(literal_match_count(original, key, limit=2), min(2, expected))

                state = {"a": original}
                host = HarnessPolicy(state, state.__getitem__, None, "json", None,
                                     direct_ptc=True, task="edit a")
                host._stage(read)
                host._settle([reading("read", src)])
                if expected == 1:
                    host._stage(proposed)
                else:
                    with self.assertRaises(InvalidTurn, msg=(src, old)):
                        host._stage(proposed)
                self.assertEqual(bool(host.pending), expected == 1, (src, old))

                def dispatch(name, args):
                    if name == "read_file":
                        return dict(ok=True, content=state["a"].decode())
                    self.assertEqual(expected, 1, (src, old))
                    state["a"] = original.replace(key, b"Z", 1)
                    return dict(ok=True)

                guard = EditGuard(state, state.__getitem__, dispatch)
                guard.call("read_file", dict(path="a"))
                result = guard.call("edit_file", dict(path="a", old_string=old, new_string="Z"))
                if expected == 1:
                    self.assertTrue(result["ok"])
                    self.assertEqual(state["a"], original.replace(key, b"Z", 1))
                else:
                    self.assertEqual(result["error"], "not_unique")
                    self.assertEqual(result["matches"], expected)
                    self.assertEqual(state["a"], original)
        self.assertEqual(checked, 15300)

    def test_utf8_and_line_boundaries(self):
        for data, pattern, count in [
            ("哈哈哈", "哈哈", 2), ("😀😀😀😀", "😀😀", 3),
            ("a\nb\na\nb\na", "a\nb\na", 2),
            ("a\r\na\r\na", "a\r\na", 2),
            ("a\r\nb\r\nc", "b\r\nc", 1),
            ("ababa", "aba", 2), ("aaaaa", "aaa", 3), ("aab", "aa", 1),
            ("x哈哈", "哈哈", 1), ("哈", "哈哈", 0)
        ]:
            with self.subTest(data=data, pattern=pattern):
                self.assertEqual(literal_match_count(data.encode(), pattern.encode()), count)
        with self.assertRaises(ValueError):
            literal_match_count(b"abc", b"")

    def test_guard_counts_after_crlf_conversion_even_for_deletion(self):
        state = {"a": b"a\r\na\r\na"}
        for replacement in ("", "Z"):
            def read_only(name, args):
                self.assertEqual(name, "read_file")
                return dict(ok=True, content="a\na\na")
            guard = EditGuard(state, state.__getitem__, read_only)
            guard.call("read_file", dict(path="a"))
            reply = guard.call("edit_file", dict(path="a", old_string="a\na", new_string=replacement))
            self.assertEqual((reply["error"], reply["matches"]), ("not_unique", 2))

    def test_native_handoff_does_not_publish_ambiguous_proposal(self):
        for original, old in [("哈哈哈", "哈哈"), ("A\r\nA\r\nA", "A\r\nA")]:
            state = {"a": original.encode()}
            policy = HarnessPolicy(state, state.__getitem__, None, "xml", None)
            policy._stage([call("read", "read", "a")])
            text = "\n".join(f"{n}: {line}" for n, line in enumerate(original.splitlines(), 1))
            body = f"<content>\n{text}\n\n(End of file - total {len(original.splitlines())} lines)\n</content>"
            policy._settle([dict(role="tool", tool_call_id="read", content=body)])
            with self.assertRaisesRegex(InvalidTurn, "ambiguous"):
                policy._stage([call("edit", "edit", "a", old_string=old, new_string="B")])
            self.assertFalse(policy.pending)
            self.assertNotIn("edit", policy.ids)

    def test_guard_replay_after_old_text_disappears(self):
        for reread in (False, True):
            state = {"a": b"old"}
            writes = []

            def dispatch(name, args):
                if name == "read_file":
                    return dict(ok=True, content=state["a"].decode())
                writes.append(args)
                state["a"] = b"new"
                return dict(ok=True)

            guard = EditGuard(state, state.__getitem__, dispatch)
            args = dict(path="a", old_string="old", new_string="new")
            guard.call("read_file", dict(path="a"))
            self.assertTrue(guard.call("edit_file", args)["ok"])
            if reread:
                guard.call("read_file", dict(path="a"))
            self.assertEqual(guard.call("edit_file", args)["error"], "duplicate_write")
            self.assertEqual(guard.call("read_file", dict(path="a"))["error"], "task_stopped")
            self.assertEqual(len(writes), 1)


if __name__ == "__main__":
    unittest.main()
