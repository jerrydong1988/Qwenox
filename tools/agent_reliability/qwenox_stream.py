"""Strict Qwenox Chat Completions SSE collector for isolated file agents.

Keep the original frames for native clients, but release nothing until
the entire turn has been checked. In particular HTTP 200 can end in error.
"""
import json

if __package__:
    from .read_policy import InvalidTurn, MAX_READS, _unique, _invalid_number
else:
    from read_policy import InvalidTurn, MAX_READS, _unique, _invalid_number


def _append(calls, delta):
    i = delta.get("index")
    if type(i) is not int or not 0 <= i <= len(calls) or i >= MAX_READS:
        raise InvalidTurn("bad tool index")
    fn = delta["function"]
    if i == len(calls):
        if (set(delta) != {"index", "type", "id", "function"} or delta["type"] != "function"
                or not isinstance(fn.get("name"), str) or not fn["name"]
                or not isinstance(delta["id"], str) or not delta["id"].strip()
                or any(c["id"] == delta["id"] for c in calls)):
            raise InvalidTurn("bad tool header")
        calls.append(dict(id=delta["id"], type="function", function=dict(name=fn["name"], arguments="")))
    elif set(delta) != {"index", "function"} or set(fn) != {"arguments"}:
        raise InvalidTurn("unexpected tool continuation")
    if not set(fn) <= {"name", "arguments"} or not isinstance(fn.get("arguments", ""), str):
        raise InvalidTurn("bad tool delta")
    calls[i]["function"]["arguments"] += fn.get("arguments", "")


def collect(lines, frames, *, limit=2**20):
    """Return status, message and retain successful wire bytes in frames.

    Only single-choice Qwenox SSE with one JSON data line per event is
    supported. No partial calls on disconnect, malformed input or errors.
    """
    frames.clear()
    wire, text, calls = [], [], []
    rid = model = reason = usage = None
    done = awaiting_blank = False
    try:
        for line in lines:
            limit -= len(line)
            if limit < 0 or not line.endswith(b"\n"):
                raise InvalidTurn("invalid stream length")
            wire.append(line)
            line = line.removesuffix(b"\n").removesuffix(b"\r")
            if not line:
                awaiting_blank = False
                continue
            if done or awaiting_blank or not line.startswith(b"data: "):
                raise InvalidTurn("invalid SSE event")
            awaiting_blank = True
            if line == b"data: [DONE]":
                done = True
                continue
            obj = json.loads(line[6:].decode("utf8"), object_pairs_hook=_unique,
                             parse_constant=_invalid_number)
            if "error" in obj:
                return 502, {"error": obj["error"]}
            if not rid:
                rid, model = obj["id"], obj["model"]
            if (obj.get("object") != "chat.completion.chunk" or not rid or not model
                    or (obj["id"], obj["model"]) != (rid, model)):
                raise InvalidTurn("unexpected stream identity")
            if obj["choices"] == [] and reason and usage is None:
                usage = obj["usage"]
                if not isinstance(usage, dict):
                    raise InvalidTurn("invalid usage")
                continue
            choice, = obj["choices"]
            if choice["index"] != 0 or reason is not None:
                raise InvalidTurn("unexpected choice")
            delta = choice["delta"]
            if not set(delta) <= {"content", "role", "reasoning_content", "tool_calls"}:
                raise InvalidTurn("unknown delta")
            if delta.get("role", "assistant") != "assistant":
                raise InvalidTurn("unexpected role")
            text.append(delta.get("content", ""))
            for part in delta.get("tool_calls", []):
                _append(calls, part)
            reason = choice["finish_reason"]
        if not done or awaiting_blank or reason not in ("stop", "tool_calls", "length"):
            raise InvalidTurn("incomplete stream")
        if reason != "length" and bool(calls) != (reason == "tool_calls"):
            raise InvalidTurn("unexpected tool finish")
        msg = dict(role="assistant", content="".join(text))
        if calls and reason == "tool_calls":
            msg["tool_calls"] = calls
        result = dict(id=rid, model=model, choices=[dict(message=msg, finish_reason=reason)], usage=usage)
        if reason != "length":
            frames.extend(wire)
        return 200, result
    except InvalidTurn:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError) as exc:
        raise InvalidTurn("malformed SSE") from exc
