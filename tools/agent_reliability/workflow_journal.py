"""SQLite compare-and-swap checkpoints for one host-owned tool workflow."""
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3


def _encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Journal:
    """Use a private local database and a stable ID across all workers/restarts."""
    path: Path
    execution_id: str
    revision: str
    resume_only: bool = False

    def _connect(self):
        path = Path(self.path)
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("expected a private absolute database path")
        mode = "rw" if self.resume_only else "rwc"
        db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=10)
        db.execute("PRAGMA synchronous=FULL")
        return db

    def load(self, task, tools, steps):
        if not all(isinstance(k, str) and k.strip() for k in (self.execution_id, self.revision)):
            raise ValueError("missing execution identity")
        binding = _digest(_encode([1, self.execution_id, self.revision, task, tools, [s.name for s in steps]]))
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self.resume_only:
                db.execute("""CREATE TABLE IF NOT EXISTS verified_runs (
                    id TEXT PRIMARY KEY, body TEXT NOT NULL, checksum TEXT NOT NULL)""")
            row = db.execute("SELECT body,checksum FROM verified_runs WHERE id=?",
                             (self.execution_id,)).fetchone()
            if row is None:
                if self.resume_only:
                    raise ValueError("missing execution")
                state = dict(binding=binding, receipts=[], pending=None, answer=None)
                body = _encode(state)
                db.execute("INSERT INTO verified_runs VALUES (?,?,?)",
                           (self.execution_id, body, _digest(body)))
            else:
                body, checksum = row
                state = json.loads(body)
                if (_digest(body) != checksum or _encode(state) != body or state["binding"] != binding
                        or set(state) != {"binding", "receipts", "pending", "answer"}):
                    raise ValueError("invalid execution or changed workflow")
        return state

    def save(self, previous, **changes):
        """Claim exactly the snapshot we inspected, without holding locks across I/O."""
        before = _encode(previous)
        state = dict(previous, **changes)
        body = _encode(state)
        with closing(sqlite3.connect(Path(self.path).as_uri() + "?mode=rw", uri=True, timeout=10)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            updated = db.execute("""UPDATE verified_runs SET body=?,checksum=?
                WHERE id=? AND checksum=? AND body=?""",
                (body, _digest(body), self.execution_id, _digest(before), before))
            if updated.rowcount != 1:
                raise ValueError("workflow advanced in another worker")
        return state
