#!/usr/bin/env python3
"""Check the effective REQ start parameters against GEN commands, without a GPU."""
import argparse
from pathlib import Path
import re
import struct
import tempfile

from api_regression_test import check, request
from api_responses_reasoning_test import server


def float32(value):
    return struct.pack("f", float(value))


def verify_start(fields, summary, expected):
    check(re.fullmatch(expected, summary), f"request-{fields[1]}-fields", summary)
    pairs = dict(item.split("=", 1) for item in summary.split() if "=" in item)
    if "SAMPLE" in fields:
        index = fields.index("SAMPLE")
        temp, top_k, top_p, min_p, seed = fields[index + 1:index + 6]
        assert pairs["seed"].split("(")[0] == seed and pairs["top_k"] == top_k
        for key, value in (("temp", temp), ("top_p", top_p), ("min_p", min_p)):
            assert float32(pairs[key]) == float32(value), (key, summary, fields)
    else:
        assert summary.startswith("greedy") and not pairs.keys() & {"temp", "top_k", "top_p", "min_p", "seed"}
    if "PENALTY" in fields:
        index = fields.index("PENALTY")
        assert list(map(float32, pairs["penalty"].split(","))) == list(map(float32, fields[index + 1:index + 3]))
    else:
        assert "penalty" not in pairs
    count = fields[fields.index("BIAS") + 1] if "BIAS" in fields else None
    assert pairs.get("bias") == count
    assert ("logprobs" in summary) == ("LOGPROBS" in fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    args = parser.parse_args()
    default = r"sampled temp=1 top_k=20 top_p=0\.95 min_p=0 seed="
    expected = []
    with tempfile.TemporaryDirectory(prefix="qwenox-req-start-") as tmp:
        root = Path(tmp)
        with server(args.api, 1, trace_dir=root) as (base, _):
            def generate(pattern, endpoint="/v1/completions", **body):
                if endpoint == "/v1/completions":
                    body["prompt"] = "hi"
                status, _, raw = request(base, endpoint, {"max_tokens": 4, **body})
                check(status == 200, endpoint, raw[:300])
                expected.append(pattern)

            generate(default + r"\d+\(random\)")
            generate(default + r"\d+\(random\)", seed=None)
            generate(default + r"0\(pinned\) penalty=0\.5,-0\.25 bias=2 logprobs",
                     seed=0, presence_penalty=0.5, frequency_penalty=-0.25,
                     logit_bias={"1024": 1, "1025": -2}, logprobs=True)
            generate(r"sampled temp=0\.8 top_k=0 top_p=0 min_p=0 seed=18446744073709551615\(pinned\)",
                     temperature=0.8, top_k=0, top_p=0, seed="18446744073709551615")
            generate("greedy", temperature=0, seed=11, top_k=123)
            generate("greedy bias=1", temperature=0, logit_bias={"1024": 1})
            messages = [{"role": "user", "content": "hello"}]
            generate(default + r"12\(pinned\)", "/v1/chat/completions", messages=messages, seed=12)
            generate(default + r"13\(pinned\)", "/v1/responses", input="hello", seed=13)
            generate(default + r"14\(pinned\)", "/v1/messages", messages=messages, seed=14)
            status, _, raw = request(base, "/admin/overrides", {
                "temperature": {"mode": "force", "value": 0.375},
                "top_k": {"mode": "default", "value": 7},
                "max_tokens": {"mode": "force", "value": 3},
            })
            check(status == 200, "install-overrides", raw[:300])
            generate(r"sampled temp=0\.375 top_k=7 top_p=0\.95 min_p=0\.12345678 seed=17\(pinned\)",
                     temperature=0, min_p=0.12345678, seed=17)
            status, _, _ = request(base, "/admin/overrides", {"temperature": {"mode": "force", "value": 0}})
            check(status == 200, "force-greedy")
            generate("greedy", logprobs=True, temperature=1)

        lines = (root / "server.log").read_text(encoding="utf8").splitlines()
        starts = [line for line in lines if re.match(r"REQ \d+ start ", line)]
        commands = (root / "gen.log").read_text(encoding="ascii").splitlines()
        assert len(starts) == len(commands) == len(expected), (starts, commands)
        for line, command, pattern in zip(starts, commands, expected):
            fields = command.split()
            req, budget, eos = fields[1:4]
            prompt = fields[4 + int(eos)]
            match = re.fullmatch(rf"REQ {req} start \S+ prompt={prompt} max={budget} (.*)", line)
            assert match, line
            verify_start(fields, match[1], pattern)
        assert commands[-2].split()[2] == "3"
    print(f"RESULT PASS: {len(expected)} HTTP requests matched engine commands")


if __name__ == "__main__":
    main()
