"""Assemble a Windows Qwenox runtime in an empty directory, or verify an installation.

The source directories are read-only. Keep user data, caches and service.conf
outside the package. Both APIs are maintained builds, independent of the engine.
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

DLLS = ("amdhip64_7.dll", "amd_comgr.dll", "libhipblaslt.dll", "msvcp140.dll",
        "origami.dll", "rocblas.dll", "rocm_kpack.dll", "vcruntime140.dll",
        "vcruntime140_1.dll")
LIBS = ("rocblas", "hipblaslt")
HELPERS = ("eng-cli-win.exe", "qwenox-harness-sync.exe", "qwenox-memory-probe.exe")
LAUNCHERS = ("start_win.exe", "launcher_settings.exe")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def plain(p):
    require(not p.is_symlink() and not p.is_junction(), f"Redirected path: {p}")
    return p


def copy(src, dst):
    plain(src)
    require(not dst.exists(), f"Refusing to overwrite {dst}")
    if src.is_dir():
        dst.mkdir(parents=True)
        for item in src.iterdir():
            copy(item, dst / item.name)
    else:
        require(src.is_file(), f"Missing file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def digest(p):
    with plain(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def layout(rev, version):
    require(re.fullmatch("[a-f0-9]{40}", rev) and 7 <= len(version) <= 40
            and rev.startswith(version), "Invalid upstream commit or version")
    return {
        "schema_version": 1, "gpu_arch": "gfx1151", "version": version,
        "upstream_commit": rev,
        "active": {"directory": "build/runtime/" + version,
                   "engine": "qwenox-engine-win.exe",
                   "api_flash": "qwenox-api-flash-win.exe",
                   "api_35b": "qwenox-api-35b-win.exe"},
        "legacy": {"directory": "build/legacy", "engine": "gdec-win.exe",
                   "api_flash": "qwenox-api-flash-win.exe"},
    }


def files(root, spec):
    build = plain(root / "build")
    plain(build / "runtime")
    for item in ("qwenox-engine-win.exe", "qwenox-win.exe", "gdec-win.exe", "gdec-api-win.exe"):
        require(not plain(build / item).exists(), f"Obsolete top-level executable: {item}")
    for name in LAUNCHERS:
        yield root / name
    for name in HELPERS:
        yield build / name
    for role in ("active", "legacy"):
        entry = spec[role]
        base = plain(root / entry["directory"])
        for name in (*DLLS, entry["engine"], entry["api_flash"]):
            yield base / name
        if role == "active":
            yield base / entry["api_35b"]
        for lib in LIBS:
            db = plain(plain(base / lib) / "library")
            arch = plain(db / spec["gpu_arch"])
            require(arch.is_dir() and any(p.is_file() for p in arch.rglob("*")),
                    f"Missing GPU kernel database: {arch}")
            for item in db.rglob("*"):
                if plain(item).is_file():
                    yield item


def checksums(root, spec):
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(files(root, spec))}


def verify(root):
    spec = json.loads(plain(root / "runtime.json").read_text(encoding="utf-8-sig"))
    expected = layout(spec["upstream_commit"], spec["version"])
    hashes = spec.pop("sha256")
    require(spec == expected, "Invalid runtime layout")
    actual = checksums(root, spec)
    changed = sorted(k for k in hashes.keys() | actual.keys() if hashes.get(k) != actual.get(k))
    require(not changed, f"Runtime checksum mismatch: {changed[:4]}")
    print(f"Verified {len(actual)} files, version {spec['version']}, active and legacy")


def assemble(args):
    spec = layout(args.commit, args.commit[:7])
    root = args.destination
    require(not root.exists(), "Use a new destination")
    helpers = args.utilities or args.legacy
    for src in (args.current, args.legacy, args.launchers, helpers):
        require(plain(src).is_dir() and not root.resolve().is_relative_to(src.resolve()),
                "Keep the destination outside the source directories")
    root.mkdir(parents=True)
    for name in LAUNCHERS:
        copy(args.launchers / name, root / name)
    for name in HELPERS:
        copy(helpers / name, root / "build" / name)
    for name in ("licenses", "winlibs"):
        if (helpers / name).is_dir():
            copy(helpers / name, root / "build" / name)
    for role, src in (("active", args.current), ("legacy", args.legacy)):
        entry = spec[role]
        dest = root / entry["directory"]
        for name in (entry["engine"], *DLLS, *LIBS):
            copy(src / name, dest / name)
        copy(args.flash_api, dest / entry["api_flash"])
        if role == "active":
            copy(args.api_35b, dest / entry["api_35b"])
    spec["sha256"] = checksums(root, spec)
    (root / "runtime.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    check = sub.add_parser("verify")
    check.add_argument("root", type=Path)
    build = sub.add_parser("assemble")
    for flag in ("current", "legacy", "launchers", "flash-api", "api-35b", "destination"):
        build.add_argument("--" + flag, required=True, type=Path)
    build.add_argument("--utilities", type=Path, help="Directory with helper EXEs and licenses (defaults to --legacy)")
    build.add_argument("--commit", required=True)
    opts = parser.parse_args()
    if opts.op == "assemble":
        assemble(opts)
    else:
        verify(opts.root)
