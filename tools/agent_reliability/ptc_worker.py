"""Use the installed Windows DSH carrier with a private, matching PTC entry point."""
import hashlib
import json
from pathlib import Path
import struct

_MEMBER = "dsh/node_modules/@deepseek-ai/dsh-ptc-runtime-node/lib/process.js"


def _bootstrap(archive):
    """Read just the bundled Node entry point. Never extract paths from the archive."""
    with archive.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError("missing ASAR header")
        marker, total, size, length = struct.unpack("<4I", header)
        if (marker != 4 or size + 4 != total or not 0 < length <= 32 * 1024**2
                or size != 4 + ((length + 3) // 4) * 4):
            raise ValueError("invalid ASAR header")
        entry = json.loads(f.read(length).decode("utf8"))
        for part in _MEMBER.split("/"):
            entry = entry["files"][part]
            if entry.get("unpacked") or "link" in entry:
                raise ValueError("expected a packed worker")
        n, offset = entry["size"], int(entry["offset"])
        if type(n) is not int or not 0 < n <= 4 * 1024**2 or offset < 0:
            raise ValueError("invalid worker extent")
        f.seek(8 + total + offset)
        data = f.read(n)
    info = entry["integrity"]
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != n or info["algorithm"] != "SHA256" or info["hash"] != digest:
        raise ValueError("DSH worker integrity mismatch")
    return data, digest


def stage_worker(cli, root):
    """Trusted installed CLI and new private run root, outside the editable box.

    The ASAR hash checks version consistency, not the publisher identity.
    Nothing in the application or the user's profile is patched.
    """
    cli = Path(cli).absolute()
    root = Path(root).absolute()
    if (not cli.is_file() or cli.resolve() != cli or not root.is_dir() or root.resolve() != root
            or not cli.match("resources/runtime/cli/bin/dsh.cmd")):
        raise ValueError("expected a desktop DSH CLI and private run root")
    app = cli.parents[4]
    exe = app / "DeepSeek Harness.exe"
    archive = app / "resources" / "app.asar"
    if any(not p.is_file() or p.resolve() != p for p in (exe, archive)):
        raise ValueError("unexpected DSH installation")
    data, digest = _bootstrap(archive)
    target = root / "ptc-worker.mjs"
    with target.open("xb") as out:
        out.write(data)
    verify_worker(target, digest)
    launch = dict(kind="node-script", executable=str(exe), bootstrapPath=str(target))
    return dict(id="ptc-runtime", config=dict(launch=launch)), digest


def verify_worker(path, digest):
    if (path.resolve() != path or path.stat().st_nlink != 1
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
        raise ValueError("unexpected DSH worker identity")
