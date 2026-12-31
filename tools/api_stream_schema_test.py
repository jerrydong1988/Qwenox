#!/usr/bin/env python3
"""Exercise XML admission and object equality on both API builds, without a GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json

from api_empty_edit_test import CONFIRM, SCHEMA
from api_json_tools_test import TEMPLATE
from api_regression_test import request
from api_responses_reasoning_test import frames, server
from api_strict_validation_test import CHAT, MSG, RESP, body


# api_fake_engine emits these fields in this order, in either model format.
EDIT = {"path": "demo.txt", "old_string": "private-original", "new_string": ""}
CUSTOM_CONFIRM = dict(CONFIRM, tool="my_patch")


def constraint(keyword, value):
    return {keyword: [None, value] if keyword == "enum" else value}


def submit(base, path, fmt, stream, schema, *, strict=False, approved=False,
           expected_error=None, paired=False):
    seed = (717250 if fmt == "xml" else 717251) if paired else (717238 if fmt == "xml" else 717248)
    payload = body(path, 0, stream, schema=schema, names=("my_patch",), seed=seed)
    if not strict:
        del payload["strict_tool_validation"]
    if fmt == "json":
        payload["tool_call_format"] = fmt
    if approved:
        payload["confirmed_empty_edit"] = CUSTOM_CONFIRM
    status, mime, raw = request(base, path, payload)
    sse = "event-stream" in mime
    rows = frames(raw) if sse else [json.loads(raw)]
    errors = [r.get("error") or r.get("response", {}).get("error") for r in rows]
    errors = [error for error in errors if error]
    context = (path, fmt, stream, strict, approved, expected_error, status)
    if expected_error:
        assert len(errors) == 1, context
        if path != MSG or strict or expected_error == "emptyReplacement":
            assert errors[0]["code"] == "invalid_tool_call", context
            assert errors[0]["details"]["keyword"] == expected_error, context
        if path == RESP:
            assert status == 200 and (rows[-1].get("response") or rows[-1])["status"] == "failed", context
        else:
            assert status == 502 or (stream and sse and status == 200), context
        # Check event kinds too: the original text may span multiple deltas.
        for marker in (b'"tool_calls"', b'"function_call"', b'function_call_arguments.',
                       b'"tool_use"', b'input_json_delta', b'private-original'):
            assert marker not in raw, (context, marker)
        return

    assert status == 200 and not errors and sse == stream, context
    if path == CHAT:
        if stream:
            deltas = [t for r in rows for c in r["choices"] for t in c["delta"].get("tool_calls", [])]
            assert [t["function"]["name"] for t in deltas if t.get("id")] == ["my_patch"], context
            args = json.loads("".join(t["function"]["arguments"] for t in deltas))
            assert any(c["finish_reason"] == "tool_calls" for r in rows for c in r["choices"]), context
        else:
            call, = rows[0]["choices"][0]["message"]["tool_calls"]
            args = json.loads(call["function"]["arguments"])
    elif path == RESP:
        result = rows[-1]["response"] if stream else rows[0]
        assert result["status"] == "completed", context
        item, = [x for x in result["output"] if x["type"] == "function_call"]
        if stream:
            fragments = [x["delta"] for x in rows if x["type"] == "response.function_call_arguments.delta"]
            assert "".join(fragments) == item["arguments"], context
        args = json.loads(item["arguments"])
    elif stream:
        assert rows[-1]["type"] == "message_stop", context
        args = json.loads("".join(r["delta"]["partial_json"] for r in rows
                                  if r.get("delta", {}).get("type") == "input_json_delta"))
    else:
        block, = [x for x in rows[0]["content"] if x["type"] == "tool_use"]
        args = block["input"]
    # Validation must not reorder the arguments sent back to the caller.
    assert list(args.items()) == list(EDIT.items()), context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", required=True)
    args = parser.parse_args()
    reordered = dict(reversed(list(EDIT.items())))
    with server(args.api, 2, template=TEMPLATE) as (base, _):
        for path in (CHAT, RESP, MSG):
            for stream in (False, True):
                for strict in (False, True):
                    for schema in ({"type": "object"}, {"allOf": [SCHEMA]}, {"oneOf": [SCHEMA]},
                                   {"anyOf": [SCHEMA]}, {"type": "object", "additionalProperties": True}):
                        submit(base, path, "xml", stream, schema, strict=strict,
                               expected_error="emptyReplacement")
                    for fmt in (("xml",) if path == MSG else ("xml", "json")):
                        for keyword in ("const", "enum"):
                            for literal in (EDIT, reordered):
                                submit(base, path, fmt, stream, constraint(keyword, literal),
                                       strict=strict, approved=True)
                            # An otherwise valid confirmation never overrides a genuine mismatch.
                            submit(base, path, fmt, stream, constraint(keyword, dict(EDIT, path="other")),
                                   strict=strict, approved=True, expected_error=keyword)
                            submit(base, path, fmt, stream, constraint(keyword, reordered),
                                   strict=strict, expected_error="emptyReplacement")

        # Barrier at GEN entry and mid-generation. Swap both the confirmation
        # and the format so neither state can leak from one slot to the other.
        with ThreadPoolExecutor(max_workers=2) as pool:
            for path in (CHAT, RESP, MSG):
                for stream in (False, True):
                    for keyword in ("const", "enum"):
                        for confirm_xml in (False, True):
                            x = pool.submit(submit, base, path, "xml", stream, constraint(keyword, reordered),
                                            approved=confirm_xml, paired=True,
                                            expected_error=None if confirm_xml else "emptyReplacement")
                            y = pool.submit(submit, base, RESP if path == CHAT else CHAT, "json", stream,
                                            constraint(keyword, reordered), approved=not confirm_xml, paired=True,
                                            expected_error="emptyReplacement" if confirm_xml else None)
                            x.result()
                            y.result()
    print("PASS 60 XML admission cases, 160 const/enum cases, 24 synchronized XML/JSON pairs")


if __name__ == "__main__":
    main()
