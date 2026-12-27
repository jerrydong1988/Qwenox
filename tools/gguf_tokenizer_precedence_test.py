"""Check GGUF/HF tokenizer selection through the ordinary API startup and /v1/tokenize."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

from api_disconnect_test import free_port, make_tokenizer


def gguf_string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def string_array(key, values):
    return gguf_string(key) + struct.pack("<IIQ", 9, 8, len(values)) + b"".join(map(gguf_string, values))


def check(api, root, source, directory, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GDEC_", "QWENOX_")) and k != "API_KEY"}
    env.update(TOKENIZER_DIR=str(directory), GDEC_API_TOKCACHE="0", GDEC_REQSTAT="0")
    port = free_port()
    engine_port = free_port()
    while engine_port == port:
        engine_port = free_port()
    args = [str(api), "--host", "127.0.0.1", "--port", str(port), "--tokenizer", str(source),
            "--engine", "127.0.0.1:" + str(engine_port), "--overrides", ""]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    query = urllib.request.Request(f"http://127.0.0.1:{port}/v1/tokenize", b'{"text":"Q"}',
                                   {"Content-Type": "application/json"})
    with subprocess.Popen(args, cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        try:
            if expected is None:
                assert proc.wait(timeout=10) != 0
                return
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with opener.open(query, timeout=2) as response:
                        tokens = json.load(response)["tokens"]
                    assert tokens == [expected], (source, directory, tokens, expected)
                    return
                except urllib.error.HTTPError:
                    raise
                except urllib.error.URLError:
                    time.sleep(.1)
            raise RuntimeError(f"API did not become ready with {source}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, type=Path)
    api = parser.parse_args().api.resolve()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        embedded, no_vocab = root / "model.GGUF", root / "no-vocab.gguf"
        embedded.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
                             + string_array("tokenizer.ggml.tokens", ["Q", "a", "Qa"])
                             + string_array("tokenizer.ggml.merges", ["Q a"]))
        no_vocab.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 0))
        external, bundled = root / "hf", root / "data" / "tokenizer"
        for directory, token in [(external, 2201), (bundled, 3301)]:
            directory.parent.mkdir(parents=True, exist_ok=True)
            make_tokenizer(directory)
            file = directory / "tokenizer.json"
            doc = json.loads(file.read_text(encoding="utf-8"))
            doc["model"]["vocab"]["Q"] = token
            file.write_text(json.dumps(doc), encoding="utf-8")
        check(api, root, embedded, external, 0)
        check(api, root, no_vocab, external, 2201)
        check(api, root, no_vocab, root / "missing", 3301)
        check(api, root, external, bundled, 2201)
        check(api, root, root / "missing", bundled, None)
        (bundled / "tokenizer.json").unlink()
        check(api, root, no_vocab, root / "missing", None)
    print("PASS tokenizer source selection: embedded, configured, bundled, explicit HF and missing sources")


if __name__ == "__main__":
    main()
