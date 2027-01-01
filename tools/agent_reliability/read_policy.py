"""Admission before dispatch for complete Chat Completions tool turns."""
import json

MAX_READS = 4


class InvalidTurn(ValueError):
    """Reject the entire turn, never just a suffix of a tool batch."""


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise InvalidTurn("duplicate argument")
        obj[key] = value
    return obj


def _invalid_number(value):
    raise InvalidTurn("non-finite argument")


def valid_read_paths(paths, targets):
    return (1 <= len(paths) <= MAX_READS and
            all(type(p) is str and p and p in targets for p in paths) and
            len(set(paths)) == len(paths))


def admit(calls, targets, *, allow_batch, read="read_file", edit="edit_file", path="path"):
    """Parse every call before exposing any to the host. No implicit aliases."""
    if not isinstance(calls, list) or not 1 <= len(calls) <= (MAX_READS if allow_batch else 1):
        raise InvalidTurn("invalid call count")
    ids, decoded = set(), []
    for call in calls:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            raise InvalidTurn("expected a function call")
        cid, fn = call.get("id"), call.get("function")
        if not isinstance(cid, str) or not cid.strip() or cid in ids or not isinstance(fn, dict):
            raise InvalidTurn("missing or repeated call ID or function")
        ids.add(cid)
        name, raw = fn.get("name"), fn.get("arguments")
        if name not in (read, edit) or (len(calls) > 1 and name != read):
            raise InvalidTurn("only reads may be batched")
        if not isinstance(raw, str):
            raise InvalidTurn("expected encoded arguments")
        try:
            args = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number)
        except (ValueError, RecursionError) as exc:
            raise InvalidTurn("invalid arguments") from exc
        fields = {path} if name == read else {path, "old_string", "new_string"}
        if (not isinstance(args, dict) or set(args) != fields or
                not all(isinstance(v, str) for v in args.values())):
            raise InvalidTurn("unexpected tool arguments")
        decoded.append((name, args))
    if len(calls) > 1 and not valid_read_paths([a[path] for _, a in decoded], targets):
        raise InvalidTurn("read batch must contain distinct allowlisted paths")
    return decoded


def read_choice(fmt, read, initial, first_read=None):
    """Scope first-tool selection to known file tasks. None selects the format policy."""
    if initial and (fmt == "json" if first_read is None else first_read):
        return {"type": "function", "function": {"name": read}}
    return "auto"
