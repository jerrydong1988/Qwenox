"""Task-local guards for a bounded read_file / edit_file executor.

The host supplies canonical, allowlisted file IDs, exact bytes, a trusted
acceptance check and an authorized compare-and-write operation. The guard
never opens paths supplied by the model and never executes generated code.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock
from types import MappingProxyType

if __package__:
    from .read_policy import InvalidTurn, valid_read_paths
else:
    from read_policy import InvalidTurn, valid_read_paths


def digest(data):
    return sha256(data).hexdigest()


def ambiguous_edit():
    """Host verdict about this proposal only. Never include paths or source."""
    return dict(code="ambiguous_edit", dispatched=False, minimum_matches=2,
                message="AMBIGUOUS: 原文存在多个匹配位置（包括可能的重叠匹配），本次编辑未执行。请提供包含唯一上下文的原文。")


def literal_match_count(data, old, *, limit=None):
    """Count all literal start offsets, including overlapping occurrences."""
    if not old:
        raise ValueError("expected nonempty search text")
    count = start = 0
    while (pos := data.find(old, start)) != -1:
        count += 1
        if count == limit:
            break
        start = pos + 1
    return count


@dataclass
class RevisionHistory:
    """Only committed versions are recorded. A blocked write is not a success."""
    seen: set = field(default_factory=set)
    last_edit: tuple | None = None

    def is_replay(self, before, operation):
        """Check the last committed edit even when its old text is gone."""
        return self.last_edit == (before, operation)

    def conflict(self, before, after, operation):
        if before == after or self.is_replay(before, operation):
            return "duplicate_write"
        if after in self.seen:
            return "write_oscillation"
        return None

    def committed(self, before, after, operation):
        self.seen.update((before, after))
        self.last_edit = (after, operation)


class EditGuard:
    """One instance per task. Do not key tasks by slot, model, or file name.

    snapshot(key) -> bytes. dispatch(name, args) executes the host's existing
    bounded tool, including its own version check, permission and delete gates.
    A rejected edit must guarantee no write. An exception may mean the write
    happened, so the task stops without retrying. A verifier must return True
    for the complete, immutable mapping of files; missing verification never
    implies success. Hosts must serialize external writes or use CAS.
    """
    def __init__(self, targets, snapshot, dispatch, verify=None):
        keys = tuple(targets)
        if not keys or any(type(k) is not str or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("expected distinct, nonempty target IDs")
        self._history = {k: RevisionHistory() for k in keys}
        self._snapshot = snapshot
        self._dispatch = dispatch
        self._verify = verify
        self._read = {}
        self._lock = Lock()
        self.stop_reason = None
        self.accepted = None

    def _stop(self, code):
        self.stop_reason = code
        return {"error": code}

    def _accept(self):
        if self._verify is None or self._read.keys() != self._history.keys():
            return
        files = {k: self._snapshot(k) for k in self._history}
        for k, data in files.items():
            if digest(data) != self._read[k]:
                self._read.pop(k)
                return
        if self._verify(MappingProxyType(files)) is not True:
            return
        # A slow test must not certify a version that changed while it ran.
        for k, data in files.items():
            if self._snapshot(k) != data:
                self._read.pop(k)
                return
        self.accepted = dict(self._read)
        self.stop_reason = "verified_complete"

    def call(self, name, args):
        with self._lock:
            if self.stop_reason:
                return {"error": "task_stopped", "reason": self.stop_reason}
            if not isinstance(args, dict) or name not in ("read_file", "edit_file"):
                return {"error": "invalid_arguments"}
            k = args.get("path")
            if not isinstance(k, str) or k not in self._history:
                return {"error": "path_not_allowed", "hint": "请用任务给定的准确路径。"}
            if name == "edit_file":
                return self._edit(k, args)
            if set(args) != {"path"}:
                return {"error": "invalid_arguments"}
            self._read.pop(k, None)
            reply = self._dispatch(name, args)
            if reply.get("ok") is not True:
                return reply
            data = self._snapshot(k)
            if data.decode("utf8").replace("\r\n", "\n") != reply.get("content"):
                return {"error": "version_changed"}
            self._read[k] = digest(data)
            try:
                self._accept()
            except Exception:
                return self._stop("verification_failed")
            return reply

    def read_batch(self, paths):
        """Read serially under one lock. Publish no read receipts on partial failure."""
        with self._lock:
            paths = tuple(paths)
            if self.stop_reason or not valid_read_paths(paths, self._history):
                raise InvalidTurn("invalid read batch")
            for k in paths:
                self._read.pop(k, None)

            def rejected(reason):
                return [{"error": reason, "hint": "本批读取作废，未写入，请逐个重新读取。"}
                        for _ in paths]

            try:
                versions = {k: self._snapshot(k) for k in paths}
                for k in paths:
                    result = self._dispatch("read_file", {"path": k})
                    if result.get("ok") is not True:
                        return rejected("batch_read_failed")
                    if versions[k].decode("utf8").replace("\r\n", "\n") != result.get("content"):
                        return rejected("version_changed")
                if any(self._snapshot(k) != versions[k] for k in paths):
                    return rejected("version_changed")
            except (OSError, UnicodeError):
                return rejected("batch_read_failed")
            self._read.update({k: digest(v) for k, v in versions.items()})
            try:
                self._accept()
            except Exception:
                self._stop("verification_failed")
                return rejected("verification_failed")
            return [{"ok": True, "content": versions[k].decode("utf8").replace("\r\n", "\n")}
                    for k in paths]

    def _edit(self, k, args):
        if set(args) != {"path", "old_string", "new_string"}:
            return {"error": "invalid_arguments"}
        old, new = args["old_string"], args["new_string"]
        if not isinstance(old, str) or not old or not isinstance(new, str):
            return {"error": "invalid_arguments"}
        data = self._snapshot(k)
        before = digest(data)
        history = self._history[k]
        # Match the executor's line endings without normalizing the file.
        newline = b"\r\n" if b"\r\n" in data else b"\n"

        def encode(value):
            return value.replace("\r\n", "\n").encode("utf8").replace(b"\n", newline)

        old, new = encode(old), encode(new)
        operation = (digest(old), digest(new))
        if history.is_replay(before, operation):
            return self._stop("duplicate_write")
        if k not in self._read:
            return {"error": "read_required", "hint": "先读取此文件。"}
        if before != self._read[k]:
            self._read.pop(k)
            return {"error": "version_changed", "hint": "请重新读取并保留并发修改。"}
        matches = literal_match_count(data, old)
        if matches > 1:
            self._stop("ambiguous_edit")
            diagnostic = ambiguous_edit()
            # Preserve the established error and exact match count.
            return dict(error="not_unique", matches=matches, hint=diagnostic["message"], diagnostic=diagnostic)
        if matches == 0:
            return {"error": "not_unique", "matches": matches, "hint": "没有写入，请核对文件并用唯一的原文片段。"}
        proposed = data.replace(old, new, 1)
        after = digest(proposed)
        reason = history.conflict(before, after, operation)
        if reason:
            return self._stop(reason)
        try:
            reply = self._dispatch("edit_file", args)
            if reply.get("ok") is not True:
                if reply.get("error") == "version_changed":
                    self._read.pop(k, None)
                elif self._snapshot(k) != data:
                    return self._stop("write_uncertain")
                return reply
            if self._snapshot(k) != proposed:
                return self._stop("write_uncertain")
        except Exception:
            return self._stop("write_uncertain")
        history.committed(before, after, operation)
        # A receipt is not a read-back. A successful edit always invalidates it.
        self._read.pop(k)
        return reply
