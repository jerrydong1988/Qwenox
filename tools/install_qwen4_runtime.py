"""Install the pinned upstream gfx1151 engine and a maintained qwen4-api build side by side."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile


TAG = "v0.1.8"
ARCHIVE_SHA256 = "4b90b4e546c25d40a2dccd3ba9c14296bcfefdd5aae38936272967c3e6c33ee0"
ARCHIVE_ROOT = "qwenox-0.1.8-win64"
DIRECTORY = "qwen4-35b-" + TAG
API = "qwenox-api-win.exe"
RUNTIME_FILES = {
    "qwenox-engine-win.exe", "amdhip64_7.dll", "amd_comgr.dll", "libhipblaslt.dll", "rocblas.dll",
    "rocm_kpack.dll", "origami.dll", "msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def member_path(name):
    bits = PurePosixPath(name).parts
    if not bits or bits[0] != ARCHIVE_ROOT or ".." in bits or "\\" in name:
        raise ValueError(f"Unexpected release member {name}")
    if len(bits) == 2 and bits[1] in ("LICENSE", "VERSION", "BUILD-INFO.txt"):
        return Path(bits[1])
    if len(bits) == 3 and bits[1] == "build" and bits[2] in RUNTIME_FILES:
        return Path(bits[2])
    if len(bits) > 3 and bits[1] == "build" and (
        bits[2] == "third-party-licenses" or
        (len(bits) > 5 and bits[2:5] in (("rocblas", "library", "gfx1151"), ("hipblaslt", "library", "gfx1151")))
    ):
        return Path(*bits[2:])
    return None


def regular(path):
    return path.is_file() and not path.is_symlink() and not os.path.isjunction(path)


def install(archive, api, root, staging):
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError(f"Archive does not match the official {TAG} Windows SHA-256")
    if not regular(api):
        raise ValueError("Provide the maintained executable built with build_win.sh qwen4-api")
    build = root.resolve() / "build"
    build.mkdir(exist_ok=True)
    target = build / DIRECTORY
    if build.resolve() != build or target.resolve() != target:
        raise ValueError("The destination must be a regular deployment directory")
    staging = (staging or build).resolve()
    if staging.drive != build.drive:
        raise ValueError("Use a staging directory on the deployment volume")
    with tempfile.TemporaryDirectory(prefix="qwen4-install-", dir=staging) as temp:
        stage = Path(temp).resolve() / DIRECTORY
        if stage.parent.parent != staging or target.parent != build:
            raise ValueError("Unexpected installation path")
        stage.mkdir()
        with zipfile.ZipFile(archive) as release:
            for entry in release.infolist():
                if entry.is_dir():
                    continue
                rel = member_path(entry.filename)
                if rel is None:
                    continue
                out = stage / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with release.open(entry) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        for name in RUNTIME_FILES:
            if not regular(stage / name):
                raise ValueError(f"Missing release component {name}")
        for library in ("rocblas", "hipblaslt"):
            if not any((stage / library / "library/gfx1151").glob("*")):
                raise ValueError(f"Missing gfx1151 library for {library}")
        shutil.copyfile(api, stage / API)
        if not target.exists():
            stage.rename(target)
        else:
            # Never replace the ROCm installation used by another release. For
            # this version only the locally built API may need a refresh.
            for f in stage.rglob("*"):
                if f.is_dir() or f.name == API:
                    continue
                existing = target / f.relative_to(stage)
                if existing.resolve() != existing or not regular(existing) or digest(existing) != digest(f):
                    raise ValueError(f"Existing runtime differs at {existing}")
            current = target / API
            if current.exists() and not regular(current):
                raise ValueError(f"Unexpected API destination {current}")
            if not current.exists() or digest(current) != digest(stage / API):
                os.replace(stage / API, current)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--api", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--staging-parent", type=Path)
    args = parser.parse_args()
    print(install(args.archive, args.api, args.root, args.staging_parent))
