"""Regression test for sampling presets and wire parameters across API protocols."""
import argparse
import json
import tempfile
from pathlib import Path

from api_regression_test import get, request
from api_responses_reasoning_test import server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp)
        with server(args.api, 1, trace_dir=trace) as (base, _):
            def post(path, data):
                status, _, raw = request(base, path, data)
                assert status == 200, (path, status, raw[:150])
                return json.loads(raw)

            model = json.loads(get(base, "/v1/models")[2])["data"][0]["id"]
            pinned = model + "-greedy"
            post("/admin/presets", {"name": "greedy", "table": {
                "temperature": {"value": 0, "mode": "force"}}})
            ids = [item["id"] for item in json.loads(get(base, "/v1/models")[2])["data"]]
            assert pinned in ids and model == ids[0]
            messages = [{"role": "user", "content": "hello"}]
            for path, body in [
                ("completions", {"prompt": "hello", "max_tokens": 8}),
                ("chat/completions", {"messages": messages, "max_tokens": 8}),
                ("responses", {"input": "hello", "max_output_tokens": 24}),
                ("messages", {"messages": messages, "max_tokens": 24}),
            ]:
                result = post("/v1/" + path, dict(body, model=pinned, temperature=0.8))
                assert result["model"] == pinned, (path, result.get("model"))
            for selected in [model, model + "-missing"]:
                result = post("/v1/completions", dict(prompt="hi", model=selected, temperature=0.8, max_tokens=8))
                assert result["model"] == model
            post("/admin/presets/apply", {"name": "greedy"})
            post("/v1/completions", dict(prompt="hi", model=model, temperature=0.8, max_tokens=8))
            post("/admin/presets/delete", {"name": "greedy"})
            assert pinned not in [item["id"] for item in json.loads(get(base, "/v1/models")[2])["data"]]
        commands = (trace / "gen.log").read_text(encoding="ascii").splitlines()
        assert ["SAMPLE" in cmd.split() for cmd in commands] == [False]*4 + [True, True, False], commands
    print("PASS pinned ids, four endpoints, unknown suffix, live table and deletion")


if __name__ == "__main__":
    main()
