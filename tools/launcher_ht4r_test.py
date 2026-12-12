#!/usr/bin/env python3
"""Windows CPU-only checks for the memory probe and launcher HT4R plans."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from api_disconnect_test import free_port, wait_for
from api_regression_test import get, request
from gguf_ls import BS, GT


def string(value):
    data = value.encode("utf8")
    return struct.pack("<Q", len(data)) + data


def shard(path, properties, tensors):
    """Write a GGUF v3 header and inert payloads. Sizes are independent of the probe."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(properties)))
    for key, value in properties.items():
        header.extend(string(key))
        if isinstance(value, str):
            header.extend(struct.pack("<I", 8) + string(value))
        else:
            header.extend(struct.pack("<II", 4, value))
    offset = 0
    for name, dims, kind, size in tensors:
        header.extend(string(name) + struct.pack("<I", len(dims)))
        header.extend(struct.pack("<" + "Q" * len(dims), *dims))
        header.extend(struct.pack("<IQ", kind, offset))
        offset += size
    with path.open("wb") as f:
        f.write(header)
        f.truncate((len(header) + 31) // 32 * 32 + offset)


def check_http(root, launcher, probe, payload, expected, env):
    (root / "build").mkdir()
    shutil.copyfile(probe, root / "build/qwenox-memory-probe.exe")
    (root / "service.conf").write_text("", encoding="utf8")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [launcher, "--root", str(root), "--host", "127.0.0.1",
           "--port", str(port), "--no-browser", "--no-tray"]
    child = subprocess.Popen(cmd, cwd=root, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        def ready():
            try:
                return get(base, "/api/status")[0] == 200
            except OSError:
                return False

        wait_for(ready, "launcher", timeout=15)
        status, _, data = request(base, "/api/memory-plan", payload)
        assert status == 200 and json.loads(data) == expected, data
        assert not list((root / "data").glob("memory-ipc-*"))
        request(base, "/api/shutdown", {})
    finally:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--launcher", type=Path, required=True)
    args = cli.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GDEC_", "QWENOX_"))}
    assert BS[GT[257]] == (128, 64)
    with tempfile.TemporaryDirectory(prefix="qwenox-ht4r-") as tmp:
        root = Path(tmp)
        first = root / "flash-00001-of-00002.gguf"
        second = root / "flash-00002-of-00002.gguf"
        properties = {
            "general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2560,
            "qwen4exp.expert_count": 512, "qwen4exp.expert_feed_forward_length": 640,
            "qwenox.ht4r.version": 1,
        }
        shard(first, properties, [
            ("per_layer_token_embd.weight", [160, 128], 30, 40960),
            ("output_norm.weight", [2560], 1, 5120),
        ])
        payload = {"weights_ver": "gguf", "values": {"GGUF_FILE": str(first), "MAX_CONTEXT": "4096"}}
        req, reply = root / "request.json", root / "reply.json"
        req.write_text(json.dumps(payload), encoding="utf8")

        def probe():
            subprocess.run([args.probe.resolve(), "--request", req, reply], check=True, env=env,
                           cwd=root, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
            return json.loads(reply.read_text(encoding="utf8"))

        # Tiny metadata fixtures exercise 2D and 3D blocks, scales, and the
        # exclusion of the much larger host-mapped PLE table in shard one.
        shard(second, {}, [
            ("layers.0.mlp.experts.gate_up_proj.weight", [256, 128, 4], 257, 65536),
            ("layers.0.mlp.experts.gate_up_proj.suh", [256, 4], 1, 2048),
            ("layers.0.mlp.experts.gate_up_proj.svh", [128, 4], 1, 1024),
            ("lm_head.weight", [128, 128], 257, 8192),
            ("lm_head.suh", [128], 1, 256), ("lm_head.svh", [128], 1, 256),
        ])
        plan = probe()
        assert plan["available"] and not plan["allowed"] and "HT4R" in plan["error"], plan
        assert plan["weights_gib"] * 2**30 == 5120 + 65536 + 2048 + 1024 + 8192 + 512, plan
        check_http(root, args.launcher.resolve(), args.probe.resolve(), payload, plan, env)
        for dims, size, message in [([128, 128], 8191, "past EOF"), ([128, 127], 8192, "HT4R grid"),
                                     ([128, 128, 0], 0, "HT4R grid"), ([128, 2**60], 0, "HT4R grid")]:
            shard(second, {}, [("lm_head.weight", dims, 257, size)])
            plan = probe()
            assert not plan["available"] and not plan["allowed"] and message in plan["error"], plan
    print("PASS HT4R split GGUF, dense and expert bytes, scales, PLE, Flash admission and malformed tensors")


if __name__ == "__main__":
    main()
