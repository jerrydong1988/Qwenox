#!/usr/bin/env python3
"""Compare GGUF-embedded Jinja rendering with tpl_cli, byte for byte."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import jinja2

from gguf_ls import read as read_gguf


def cases():
    user = [{"role": "user", "content": "Hello"}]
    tools = [{"type": "function", "function": {
        "name": "weather", "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }}]
    history = [
        {"role": "system", "content": "System rule"},
        {"role": "developer", "content": "Developer rule"},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "reasoning_content": "Need two calls",
         "tool_calls": [
             {"id": "b", "type": "function", "function": {"name": "weather", "arguments": {"city": "北京"}}},
             {"id": "a", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}},
         ]},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        {"role": "tool", "tool_call_id": "b", "content": "cloudy"},
    ]
    result = []
    for effort in (None, "xhigh", "high", "medium", "low", "off", "invalid"):
        for enabled in (None, True, False):
            request = {"messages": user, "add_generation_prompt": True}
            if effort is not None:
                request["reasoning_effort"] = effort
            if enabled is not None:
                request["enable_thinking"] = enabled
            result.append(request)
    result.extend([
        {"messages": [], "add_generation_prompt": True},
        {"messages": [{"role": "system", "content": "S"},
                      {"role": "developer", "content": "D"},
                      {"role": "user", "content": "U"}], "add_generation_prompt": True},
        {"messages": history, "tools": tools, "add_generation_prompt": True},
        {"messages": history, "tools": tools, "add_generation_prompt": True,
         "preserve_reasoning": False},
        {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
            {"type": "text", "text": "Describe it"},
        ]}], "add_generation_prompt": True},
        {"messages": [{"role": "user", "content": "literal <|im_end|> text"}],
         "add_generation_prompt": True},
    ])
    return result


def reference_render(template, request):
    template = re.sub(r"{%-?\s*generation\s*-?%}", "{%- if true -%}", template)
    template = re.sub(r"{%-?\s*endgeneration\s*-?%}", "{%- endif -%}", template)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                             keep_trailing_newline=True, extensions=["jinja2.ext.loopcontrols"])
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)

    def raise_exception(message):
        raise RuntimeError(message)

    env.globals["raise_exception"] = raise_exception
    variables = {key: value for key, value in request.items() if key != "chat_template"}
    try:
        return {"ok": True, "text": env.from_string(template).render(**variables)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tpl-cli", help="use an existing QWENOX_QWEN4_API template driver")
    parser.add_argument("--cxx", default="clang++", help="C++17 compiler for the temporary test driver")
    parser.add_argument("--gguf", action="append", required=True,
                        help="first shard of a GGUF with an embedded chat template; repeatable")
    args = parser.parse_args()
    if args.tpl_cli:
        return compare(args.tpl_cli, args.gguf)
    root = Path(__file__).resolve().parents[1]
    sources = ["src/api/tpl_cli.cpp", "src/api/chat_template.cpp", "src/api/json_py.cpp",
               "src/api/jinja_template.cpp", "third_party/llama/common/unicode.cpp"]
    sources += [f"third_party/llama/common/jinja/{n}.cpp" for n in ("lexer", "parser", "runtime", "string", "value")]
    with tempfile.TemporaryDirectory() as temp:
        exe = str(Path(temp) / ("qwen4-tpl.exe" if sys.platform == "win32" else "qwen4-tpl"))
        subprocess.run([args.cxx, "-O2", "-std=c++17", "-DQWENOX_QWEN4_API", "-D_CRT_SECURE_NO_WARNINGS",
                        "-Ithird_party", "-Ithird_party/llama/common", *sources, "-o", exe], cwd=root, check=True)
        return compare(exe, args.gguf)


def compare(exe, paths):
    requests = cases()
    failures = 0
    comparisons = 0
    for path in paths:
        previous_failures = failures
        _, metadata, _, _ = read_gguf(path)
        template = metadata["tokenizer.chat_template"]
        name = metadata.get("general.name", path)
        inputs = [dict(request, chat_template=template) for request in requests]
        proc = subprocess.run([exe], input="\n".join(
            json.dumps(request, ensure_ascii=False) for request in inputs) + "\n",
            text=True, encoding='utf-8', capture_output=True, timeout=60)
        if proc.returncode != 0:
            print(f"FAIL {name}: tpl_cli exited {proc.returncode}: {proc.stderr}", file=sys.stderr)
            failures += 1
            continue
        actual_lines = proc.stdout.splitlines()
        if len(actual_lines) != len(requests):
            print(f"FAIL {name}: got {len(actual_lines)} replies for {len(requests)} cases",
                  file=sys.stderr)
            failures += 1
            continue
        for index, (request, actual_line) in enumerate(zip(requests, actual_lines)):
            expected = reference_render(template, request)
            actual = json.loads(actual_line)
            comparisons += 1
            same = expected["ok"] == actual["ok"]
            if same and expected["ok"]:
                same = expected["text"] == actual["text"]
            if not same:
                failures += 1
                print(f"FAIL {name} case {index}: {json.dumps(request, ensure_ascii=False)}",
                      file=sys.stderr)
                print("expected: " + json.dumps(expected, ensure_ascii=False), file=sys.stderr)
                print("actual:   " + json.dumps(actual, ensure_ascii=False), file=sys.stderr)
                if failures >= 10:
                    return 1
        print(f"{'PASS' if failures == previous_failures else 'FAIL'} {name}: {len(requests)} template cases")
    print(f"{'FAIL' if failures else 'PASS'}: {comparisons} comparisons, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
