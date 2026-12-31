"""Bounded, transport-independent Chat Completions file-edit loop.

The caller owns the workspace, authorization, model endpoint and acceptance
contract. No filesystem, shell or network capability is granted here.
"""
import json
import time

if __package__:
    from .edit_guard import EditGuard
    from .tool_recovery import ToolRecovery
else:
    from edit_guard import EditGuard
    from tool_recovery import ToolRecovery


def run_edit_task(request, *, model, messages, tools, targets, snapshot, dispatch,
                  verify, fmt="xml", confirmation=None, max_turns=10, max_tokens=384,
                  first_read=False):
    """Run one isolated task; only verified_complete is a success.

    request(payload) returns (status, decoded JSON) for a completed response.
    Never replay transport exceptions or execute partial/parallel responses.
    confirmation() is a trusted host callback, never a model argument.
    """
    if fmt not in ("xml", "json") or max_turns < 1 or max_tokens < 1:
        raise ValueError("invalid format or budget")
    guard = EditGuard(targets, snapshot, dispatch, verify)
    history = list(messages)
    recovery = ToolRecovery(2)
    steps, errors = [], []
    finish = "limit"
    for turn in range(1, max_turns + 1):
        choice = "auto"
        if first_read and turn == 1:
            choice = {"type": "function", "function": {"name": "read_file"}}
        body = dict(model=model, messages=history.copy(), tools=tools, tool_choice=choice,
                    tool_call_format=fmt, strict_tool_validation=True, parallel_tool_calls=False,
                    temperature=0, max_tokens=max_tokens, enable_thinking=False)
        approved = confirmation() if confirmation else None
        if approved:
            body["confirmed_empty_edit"] = approved
        tick = time.perf_counter()
        status, value = request(body)
        step = dict(turn=turn, confirmed=bool(approved), start=tick, end=time.perf_counter(),
                    status=status, usage=value.get("usage"), req=value.get("id"))
        steps.append(step)
        if status != 200:
            err = value.get("error", {})
            details = err.get("details") or {}
            why = details.get("keyword") or err.get("code") or str(status)
            step.update(error=why, diagnostic=details)
            errors.append(why)
            if why == "emptyReplacement":
                finish = "api_block"
                break
            feedback = recovery.feedback(err.get("code"), err.get("message", ""), tools)
            if feedback is None:
                finish = "request_error"
                break
            history.append(feedback)
            step["feedback"] = feedback["content"]
            continue

        ch = value["choices"][0]
        msg = ch["message"]
        calls = msg.get("tool_calls") or []
        step.update(reason=ch["finish_reason"], text=msg.get("content") or "")
        if ch["finish_reason"] == "length":
            finish = "length"
            break
        if not calls:
            finish = "unverified_final"
            break
        if len(calls) != 1 or ch["finish_reason"] != "tool_calls":
            finish = "invalid_batch"
            break
        call = calls[0]
        fn = call["function"]
        args = json.loads(fn["arguments"])
        step.update(tool=fn["name"], args=args)
        result = guard.call(fn["name"], args)
        step["result"] = result
        if result.get("error"):
            errors.append(result["error"])
            step["error"] = result["error"]
        if guard.stop_reason:
            finish = guard.stop_reason
            break
        if result.get("error") == "client_denied":
            finish = "client_block"
            break
        if len(errors) >= 4:
            finish = "errors"
            break
        history.extend([dict(role="assistant", content=step["text"], tool_calls=calls),
                        dict(role="tool", tool_call_id=call["id"],
                             content=json.dumps(result, ensure_ascii=False, separators=(",", ":")))])
    return dict(steps=steps, errors=errors, finish=finish, accepted=guard.accepted,
                success=finish == "verified_complete")
