"""Run a single disposable DSH headless session against a loopback Qwenox API.

For trusted synthetic test inputs only. The bridge never executes file edits:
it validates a complete model response and lets DSH dispatch native tools.
"""
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import threading
import time

if __package__:
    from .ptc_worker import stage_worker, verify_worker
    from .qwenox_stream import collect
    from .read_policy import _unique, _invalid_number
    from .harness_policy import HarnessPolicy, InvalidTurn, argument_digest, check_status, digest, receipt_text
else:
    from ptc_worker import stage_worker, verify_worker
    from qwenox_stream import collect
    from read_policy import _unique, _invalid_number
    from harness_policy import HarnessPolicy, InvalidTurn, argument_digest, check_status, digest, receipt_text


VERIFIED = "[local verifier] verified_complete"


def check_events(stdout, confirmed, inputs=None):
    """Check actual headless JSONL independently of the provider messages."""
    started, finished = set(), set()
    session = None
    ended = final = False
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line, object_pairs_hook=_unique, parse_constant=_invalid_number)
        except (ValueError, RecursionError):
            raise InvalidTurn("malformed headless event") from None
        if final or not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise InvalidTurn("unexpected headless event")
        kind = event["type"]
        if kind == "session":
            if session is not None or not isinstance(event.get("sessionId"), str) or not event["sessionId"]:
                raise InvalidTurn("invalid headless session")
            session = event["sessionId"]
        elif kind in ("tool_call", "tool_result"):
            check_status(event)
            cid = event.get("callId")
            if not session or ended or not isinstance(cid, str) or cid not in confirmed:
                raise InvalidTurn("unknown headless call")
            name, expected = confirmed[cid]
            if kind == "tool_call":
                if cid in started or event.get("tool") != name:
                    raise InvalidTurn("conflicting headless call")
                if inputs is not None and inputs.get(cid) != argument_digest(event.get("input")):
                    raise InvalidTurn("headless arguments differ from dispatch")
                started.add(cid)
            else:
                if cid not in started or cid in finished or event.get("status") != "completed":
                    raise InvalidTurn("unconfirmed headless result")
                try:
                    actual = digest(receipt_text(event.get("result")).encode("utf8"))
                except UnicodeError:
                    raise InvalidTurn("invalid headless receipt encoding") from None
                if actual != expected:
                    raise InvalidTurn("headless receipt mismatch")
                finished.add(cid)
        elif kind == "error":
            raise InvalidTurn("headless error")
        elif kind == "final" or (kind == "status" and event.get("phase") == "turn_end"):
            check_status(event)
            reason = event.get("reason")
            if not isinstance(reason, dict) or reason.get("kind") != "completed" or finished != confirmed.keys():
                raise InvalidTurn("incomplete headless turn")
            if kind == "final":
                if not ended or not session or event.get("sessionId") != session or event.get("text") != VERIFIED:
                    raise InvalidTurn("unverified headless final")
                final = True
            elif ended:
                raise InvalidTurn("duplicate headless turn")
            else:
                ended = True
    if not final:
        raise InvalidTurn("missing headless final")


def profile(port, *, ptc=False):
    provider = dict(api="openai-completions", baseURL=f"http://127.0.0.1:{port}/v1",
                    apiKeyEnv="QX_LOCAL_STUB", displayName="Qwenox local test",
                    models=[dict(id="qwen3.8-flash-next", name="Flash Next",
                                 contextWindow=8192, maxTokens=1024, input=["text"])])
    disabled = ("tool-registry-ptc tool-bash tool-pwsh tool-jobs tool-web tool-agent-team "
                "tool-subagent-control tool-subagent tool-subagent-fork tool-skill tool-todo "
                "tool-goal tool-fs-search session-title-llm session-telemetry-otel llm-retry")
    patch = [
        dict(id="llm-pi-ai", config=dict(providers={"local-qx": provider})),
        dict(id="agent-default-model", config=dict(provider="local-qx", model="qwen3.8-flash-next")),
        dict(id="tool-registry-native", disabled=False),
        *[dict(id=i, disabled=True) for i in disabled.split()],
    ]
    if ptc:
        # Leave DSH's own registry defaults intact.
        return [p for p in patch if not p["id"].startswith("tool-registry-")]
    return patch


def environment(root, token):
    home, tmp = root / "home", root / "tmp"
    local, roaming = home / "AppData/Local", home / "AppData/Roaming"
    for p in (local, roaming, tmp):
        p.mkdir(parents=True)
    keep = ("PATH PATHEXT SYSTEMROOT WINDIR COMSPEC PROGRAMDATA PROGRAMFILES PROGRAMFILES(X86) "
            "PROCESSOR_ARCHITECTURE NUMBER_OF_PROCESSORS USERNAME USERDOMAIN SYSTEMDRIVE PUBLIC OS")
    env = {k: v for k, v in os.environ.items() if k.upper() in keep.split()}
    env.update(HOME=str(home), USERPROFILE=str(home), APPDATA=str(roaming), LOCALAPPDATA=str(local),
               DSH_HOME=str(home / ".dsh"), DSH_CONFIG_DIR=str(home / ".dsh"), TEMP=str(tmp), TMP=str(tmp),
               QX_LOCAL_STUB=token, HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1",
               NO_PROXY="127.0.0.1,localhost", NO_COLOR="1", DSH_TELEMETRY_OTLP_URL="http://127.0.0.1:1")
    return env


def stream(reply):
    """Convert a validated non-streaming turn into the SSE expected by pi-ai."""
    if reply is None:
        # Explicitly identify this as a client-side termination receipt.
        reply = dict(id="chatcmpl-local-verified", model="qwen3.8-flash-next", choices=[
            dict(message=dict(role="assistant", content=VERIFIED),
                 finish_reason="stop")])
    choice = reply["choices"][0]
    msg = choice["message"]
    delta = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        delta["tool_calls"] = [
            dict(index=i, type="function", id=c["id"], function={
                "name": c["function"]["name"], "arguments": c["function"]["arguments"]})
            for i, c in enumerate(msg["tool_calls"])]
    for fields, reason in [(delta, None), ({}, choice["finish_reason"])]:
        chunk = dict(id=reply["id"], model=reply["model"], created=int(time.time()),
                     object="chat.completion.chunk", choices=[dict(index=0, delta=fields, finish_reason=reason)])
        if reason and "usage" in reply:
            chunk["usage"] = reply["usage"]
        yield b"data: " + json.dumps(chunk).encode() + b"\n\n"
    yield b"data: [DONE]\n\n"


def run_headless(cli, root, api_port, files, task, fmt, verify, timeout=150, *,
                 ptc=False, streaming=False, direct_ptc=False, first_run_code=None, journal=None):
    """Create a new workspace, never accept an existing project as the run directory."""
    if not isinstance(task, str) or not task.strip() or type(api_port) is not int or not 0 < api_port < 65536:
        raise ValueError("expected a task and a loopback API port")
    if direct_ptc:
        ptc = streaming = True
    root = Path(root).absolute()
    if not files or fmt not in ("xml", "json") or root.resolve() != root:
        raise ValueError("expected a new, private workspace")
    if journal is not None:
        # DSH owns the worker and has no per-call recovery API. Fence the
        # entire session before creating a workspace or starting a child.
        binding = [str(root), str(cli), fmt, ptc, streaming, direct_ptc, first_run_code,
                   {k: digest(v) for k, v in files.items()}]
        state = journal.load(task, binding, [])
        if state["pending"] is not None:
            raise InvalidTurn("unconfirmed headless session; reconcile before retry")
        if state["answer"] is not None:
            record = state["answer"]
            restored = {}
            for name in files:
                path = root / "workspace" / name
                if (not path.is_relative_to(root / "workspace") or path.resolve() != path
                        or not path.is_file() or path.stat().st_nlink != 1):
                    raise InvalidTurn("unexpected recovered workspace")
                restored[name] = path.read_bytes()
            if ({k: digest(v) for k, v in restored.items()} != record["files"]
                    or verify is None or verify(dict(restored)) is not True):
                raise InvalidTurn("recovered workspace no longer verified")
            return dict(completed=True, recovered=True, unconfirmed=False, diagnostic=None,
                        worker_hash=record["worker"], exit=0, failures=[], transport=[], requests=[],
                        events="", stderr="", files=restored)
        state = journal.save(state, pending={"session": "started"})
    root.mkdir(exist_ok=False)
    box = root / "workspace"
    box.mkdir()
    for name, data in files.items():
        p = box / name
        if (any(part.endswith((" ", ".")) for part in name.split("/")) or
                not p.resolve().is_relative_to(box) or p.resolve() != p or
                not name or ":" in name or "\\" in name or name != p.relative_to(box).as_posix()):
            raise ValueError("unsafe fixture name")
        p.parent.mkdir(exist_ok=True, parents=True)
        with p.open("xb") as f:
            f.write(data)

    def snapshot(name):
        p = box / name
        if name not in files or p.resolve() != p or p.stat().st_nlink != 1:
            raise InvalidTurn("unexpected workspace identity")
        return p.read_bytes()

    frames, transport = [], []

    def generate(body):
        if streaming:
            body = dict(body, stream=True, stream_options={"include_usage": True})
        conn = http.client.HTTPConnection("127.0.0.1", api_port, timeout=60)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json"})
            res = conn.getresponse()
            if streaming and res.status == 200:
                if res.headers.get_content_type() != "text/event-stream":
                    raise InvalidTurn("expected SSE")
                status, value = collect(res, frames)
                transport.append(dict(status=status, events=sum(x.startswith(b"data:") for x in frames),
                                      req=value.get("id"), usage=value.get("usage")))
                return status, value
            return res.status, json.load(res)
        finally:
            conn.close()

    policy = HarnessPolicy(files, snapshot, verify, fmt, generate, task=task, ptc=ptc,
                           direct_ptc=direct_ptc, first_run_code=first_run_code, workspace=box)
    token = secrets.token_hex(24)
    failures = []

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != "Bearer " + token:
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if failures or not 0 < size <= 2**20:
                    raise InvalidTurn("invalid request or session closed")
                body = json.loads(self.rfile.read(size), object_pairs_hook=_unique, parse_constant=_invalid_number)
                if streaming and body.get("stream") is not True:
                    raise InvalidTurn("DSH did not request SSE")
                reply = policy.respond(body)
                # Only the P2 translation path needs new tool frames.
                if streaming and (not ptc or direct_ptc) and reply is not None:
                    chunks = list(frames)
                else:
                    chunks = list(stream(reply))
            except Exception as exc:
                failures.append(str(exc) if isinstance(exc, InvalidTurn) else type(exc).__name__)
                if policy.diagnostic is not None:
                    # A policy rejection must not look like a verified completion.
                    body = json.dumps({"error": {"type": "invalid_request_error",
                                                 **policy.diagnostic}}, ensure_ascii=False).encode("utf8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                return self.send_error(400, "Local tool policy stopped the session")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.writelines(chunks)

    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        patch = root / "local.yml"
        config = profile(srv.server_port, ptc=ptc)
        worker_hash = None
        if ptc and os.name == "nt" and Path(cli).match("resources/runtime/cli/bin/dsh.cmd"):
            launch, worker_hash = stage_worker(cli, root)
            config.append(launch)
        patch.write_text(json.dumps(config), encoding="utf8")
        env = environment(root, token)
        worker = threading.Thread(target=srv.serve_forever, daemon=True)
        worker.start()
        try:
            cmd = [str(cli), "headless", "--patch", str(patch), "--json",
                   "--permission-mode", "workspace-write", "--approval-policy", "never", "-"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with subprocess.Popen(cmd, cwd=box, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, creationflags=flags) as result:
                try:
                    stdout, stderr = result.communicate(task.encode("utf8"), timeout=timeout)
                except BaseException:
                    # dsh.cmd starts an Electron child. Stop this launch tree only.
                    if os.name == "nt" and result.poll() is None:
                        kill = Path(os.environ["SYSTEMROOT"]) / "System32" / "taskkill.exe"
                        subprocess.run([str(kill), "/PID", str(result.pid), "/T", "/F"],
                                       capture_output=True, creationflags=flags)
                    if result.poll() is None:
                        result.kill()
                    raise
        finally:
            srv.shutdown()
            worker.join()
    if worker_hash:
        verify_worker(root / 'ptc-worker.mjs', worker_hash)
    final = {p: snapshot(p) for p in files}
    if policy.completed and not failures:
        try:
            check_events(stdout, policy.confirmed, policy.input_hashes)
        except InvalidTurn as exc:
            failures.append(str(exc))
    complete = (policy.completed and result.returncode == 0 and not failures and
                all(policy.reads[p] == digest(data) for p, data in final.items()))
    uncertain = not complete and (policy.unconfirmed or bool(policy.pending) or
                                  any("file_path" in r for r in policy.receipts.values()))
    if journal is not None and complete:
        record = dict(files={k: digest(v) for k, v in final.items()}, worker=worker_hash,
                      inputs=policy.input_hashes, confirmed=policy.confirmed)
        journal.save(state, pending=None, answer=record)
    return dict(diagnostic=policy.diagnostic, unconfirmed=uncertain, worker_hash=worker_hash, exit=result.returncode, completed=complete, failures=failures, transport=transport,
                requests=policy.requests, events=stdout.decode("utf8", "replace").replace(token, "***"),
                stderr=stderr.decode("utf8", "replace").replace(token, "***"),
                files=final)
