"""Cooperative compare-and-replace for private, local test workspaces.

All writers must use the same lock protocol. This does not mediate native
DSH edits, handle untrusted directories or guarantee power-loss durability.
The host owns authorization, selection of files and replacement contents.
"""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import stat


class VersionChanged(Exception):
    """The caller must read again before proposing any edit."""


class RecoveryRequired(Exception):
    """Do not retry a write until a trusted host checks the live version."""


def version(data):
    return sha256(data).hexdigest()


def _check(path, *, directory=False):
    st = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if (not kind(st.st_mode) or getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or (not directory and st.st_nlink != 1)):
        raise ValueError("unexpected file identity")


def _write_new(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def _exclusive(path):
    # The lock file is stable across os.replace and process death. Never
    # unlink it while the workspace remains available to other processes.
    if os.path.lexists(path):
        _check(path)
    with path.open("a+b") as lock:
        _check(path)
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError("workspace writer busy") from exc
        # Closing the file releases the OS lock on both platforms.
        yield


class VersionedFile:
    """Single registered file. Never construct a target from model arguments.

    Use read() to take a version, then replace(version(bytes), authorized_bytes).
    After any interruption call recover() and discard old read permits. Even
    a 'committed' result needs a fresh read and task-level verification.
    """
    def __init__(self, root, relative):
        root = Path(root).absolute()
        path = root / relative
        if (root.resolve() != root or not relative or ":" in relative or "\\" in relative
                or not path.is_relative_to(root) or path.relative_to(root).as_posix() != relative
                or any(x.casefold() in ("..", ".qwenox-txn") or x.endswith((" ", ".")) for x in relative.split("/"))):
            raise ValueError("expected a canonical workspace file")
        _check(root, directory=True)
        for parent in path.relative_to(root).parents:
            _check(root / parent, directory=True)
        _check(path)
        if path.resolve() != path:
            raise ValueError("unexpected alias")
        self.path = path.resolve()
        state = self.path.parent / ".qwenox-txn"
        state.mkdir(exist_ok=True)
        _check(state, directory=True)
        key = version(os.fsencode(os.path.normcase(self.path.name)))
        self.state = state
        self.lock = state / (key + ".lock")
        self.intent = state / (key + ".intent")
        self.pending = state / (key + ".pending")
        self.stage = state / (key + ".stage")

    @contextmanager
    def _locked(self):
        _check(self.state, directory=True)
        if self.path.resolve() != self.path:
            raise ValueError("unexpected workspace alias")
        with _exclusive(self.lock):
            yield

    def _live(self):
        _check(self.path)
        return self.path.read_bytes()

    def _clean(self):
        if any(os.path.lexists(p) for p in (self.intent, self.pending, self.stage)):
            raise RecoveryRequired("interrupted transaction")

    def read(self):
        with self._locked():
            self._clean()
            return self._live()

    def replace(self, expected, data):
        """The host must validate the edit and any deletion before this call."""
        if type(data) is not bytes or not data:
            raise ValueError("expected nonempty replacement bytes")
        with self._locked():
            self._clean()
            before = version(self._live())
            if before != expected:
                raise VersionChanged
            after = version(data)
            if before == after:
                raise ValueError("duplicate write")
            _write_new(self.pending, (before + "\n" + after).encode("ascii"))
            os.replace(self.pending, self.intent)
            _write_new(self.stage, data)
            if version(self._live()) != before:
                raise RecoveryRequired("external version change")
            os.replace(self.stage, self.path)
            if version(self._live()) != after:
                raise RecoveryRequired("unexpected replacement")
            self.intent.unlink()
            return after

    def recover(self):
        """Classify interrupted writes without replaying or restoring bytes."""
        with self._locked():
            for path in (self.intent, self.stage, self.pending):
                if os.path.lexists(path):
                    _check(path)
            live = version(self._live())
            if not self.intent.exists():
                if self.stage.exists():
                    raise RecoveryRequired("stage without intent")
                if self.pending.exists():
                    self.pending.unlink()
                    return "not_started"
                return "clean"
            record = self.intent.read_bytes()
            if (self.pending.exists() or len(record) != 129 or record[64] != 10
                    or any(c not in b"0123456789abcdef" for c in record[:64] + record[65:])
                    or record[:64] == record[65:]):
                raise RecoveryRequired("inconsistent intent")
            before, after = record.decode("ascii").split("\n")
            if live == before:
                # The old file survived, even if staging only partially finished.
                if self.stage.exists():
                    self.stage.unlink()
                result = "prior_intact"
            elif live == after and not self.stage.exists():
                result = "committed"
            else:
                raise RecoveryRequired("unrecognized live version")
            self.intent.unlink()
            return result
