#!/usr/bin/env python3
"""Deterministic line-protocol engine used by api_regression_test.py.

Run this on port 18730, start gdec-api with --engine 127.0.0.1:18730 and
--port 18731, then run api_regression_test.py against that API port.
"""
import argparse
import json
import re
from pathlib import Path
import select
import socket
import struct
import threading
import time


def send_line(conn, line):
    conn.sendall((line + "\n").encode("ascii"))


SLOTS = 1
POOL = 0
INFO_FILE = None
GEN_LOG = None
TRACE = []
TRACE_LOCK = threading.Lock()
IDS_LOG = []  # Test-only wire evidence for count/literal-range requests.
RESUME_LOG = []
JSON_PAIR = threading.Barrier(2)


def handle(conn):
    pending = b""

    def record_cancel(req):
        with TRACE_LOCK:
            for entry in TRACE:
                if entry["req"] == req:
                    entry["cancel"] += 1

    def cancellable(req, seed):
        nonlocal pending
        entry = {"req": req, "seed": seed, "cancel": 0, "tokens": 0, "done": False}
        with TRACE_LOCK:
            TRACE.append(entry)
        if seed == 616164:
            # Fault injection: acknowledge neither GEN nor cancel. The API
            # must retire this connection after its cancellation grace period.
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                pending += chunk
                while b"\n" in pending:
                    command, pending = pending.split(b"\n", 1)
                    if command == f"X {req}".encode("ascii"):
                        record_cancel(req)
        deadline = time.monotonic() + (2.2 if seed == 616163 else 6.0)
        cancelled = False
        while time.monotonic() < deadline:
            if seed != 616162:
                conn.sendall((f"T {req} 12675 -0.125\n" * 32).encode("ascii"))
                with TRACE_LOCK:
                    entry["tokens"] += 32
            if select.select([conn], [], [], 0.01)[0]:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                pending += chunk
            while b"\n" in pending:
                command, pending = pending.split(b"\n", 1)
                if command == f"X {req}".encode("ascii"):
                    record_cancel(req)
                    if not cancelled:
                        cancelled = True
                        deadline = time.monotonic() + 1.2
        send_line(conn, f"T {req} 12675 -0.125")
        reason = "cancel" if cancelled else "done"
        send_line(conn, f"D {req} {reason} 0 0 0.0 0.0 0 0 0 0 0")
        with TRACE_LOCK:
            entry["done"] = True

    def read_exact(size):
        nonlocal pending
        while len(pending) < size:
            chunk = conn.recv(min(65536, size - len(pending)))
            if not chunk:
                return None
            pending += chunk
        result, pending = pending[:size], pending[size:]
        return result

    with conn:
        while True:
            while b"\n" not in pending:
                chunk = conn.recv(65536)
                if not chunk:
                    return
                pending += chunk
            raw, pending = pending.split(b"\n", 1)
            line = raw.decode("ascii", "strict")
            if line == "PING":
                send_line(conn, "PONG")
                continue
            if line == "INFO":
                if INFO_FILE is not None:
                    reply = INFO_FILE.read_text(encoding="ascii").strip()
                    if reply == "HANG":
                        time.sleep(2)
                    else:
                        send_line(conn, reply)
                        continue
                pool = f" {POOL}" if POOL > 0 else ""
                send_line(conn, f"I 1 0 262144 8 1 1 0 0 0 {SLOTS} 262144 0 1{pool}")
                continue
            if line == "MEM":
                send_line(conn, "M 1 100 120 200 10 20 310 900 1000 100 400 50")
                continue
            if line == "CSTAT":
                send_line(conn, "C fake")
                continue
            if line == "TESTSTATE":
                with TRACE_LOCK:
                    send_line(conn, json.dumps(TRACE))
                continue
            if line == "IDSLOG":
                with TRACE_LOCK:
                    send_line(conn, json.dumps(IDS_LOG))
                    IDS_LOG.clear()
                continue
            if line == "RESUMELOG":
                with TRACE_LOCK:
                    send_line(conn, json.dumps(RESUME_LOG))
                    RESUME_LOG.clear()
                continue
            if line.startswith("X "):
                record_cancel(int(line.split()[1]))
                continue
            if not line.startswith("GEN "):
                continue
            if GEN_LOG is not None:
                with TRACE_LOCK, GEN_LOG.open("a", encoding="ascii") as trace:
                    print(line, file=trace)

            fields = line.split()
            req = int(fields[1])
            n_eos = int(fields[3])
            n_ids_at = 4 + n_eos
            n_ids = int(fields[n_ids_at])
            ids = [int(v) for v in fields[n_ids_at + 1:n_ids_at + 1 + n_ids]]
            with TRACE_LOCK:
                IDS_LOG.append(ids)

            grids = []
            if "MROPE" in fields:
                at = fields.index("MROPE")
                count = int(fields[at + 1])
                values = [int(value) for value in fields[at + 2:at + 2 + count * 3]]
                if len(values) != count * 3:
                    return
                grids = [tuple(values[index:index + 3])
                         for index in range(0, len(values), 3)]

            frame_ok = True
            if "VIMG" in fields:
                at = fields.index("VIMG")
                count = int(fields[at + 1])
                frame_ok = count == len(grids) and count <= 8
                for index in range(count):
                    header = read_exact(16)
                    if header is None:
                        return
                    magic, patches, nbytes = struct.unpack("<IIQ", header)
                    if nbytes > 512 * 1024 * 1024:
                        return
                    payload = read_exact(nbytes)
                    if payload is None:
                        return
                    expected = grids[index][0] * grids[index][1] * grids[index][2]
                    frame_ok = (frame_ok and magic == 0x56494D31 and
                                patches == expected and nbytes == patches * 1536 * 4)
            elif grids:
                frame_ok = False
            if not frame_ok:
                send_line(conn, f"D {req} error 0 0 0.0 0.0 0 0 0 0 0")
                continue

            seed = int(fields[fields.index("SAMPLE") + 5]) if "SAMPLE" in fields else 0
            # Byte-tokenizer Responses fixtures: real reasoning, tool ordering,
            # UTF-8 fragmentation, cached usage, and failures before/after SSE.
            if 719100 <= seed <= 719107:
                reasoning = "先检查输入。Let me check."
                call = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"
                variants = [reasoning + "</think>\n\n42", reasoning,
                            reasoning + "</think>\n\n" + call, reasoning,
                            reasoning, "", reasoning + "</think>\n\n" + call.replace("read_file", "unknown_file"),
                            "42"]
                tokens = [1024 + b for b in variants[seed - 719100].encode()]
                for token in tokens:
                    send_line(conn, f"T {req} {token} -0.1")
                reason = "error" if seed in (719104, 719105) else "length" if seed == 719103 else "done"
                send_line(conn, f"D {req} {reason} {n_ids} {len(tokens)} 1.0 2.0 0 0 0 7 0")
                continue
            # Byte-tokenizer fixtures: identify the case from the original prompt
            # even in greedy mode (which carries no seed in the wire protocol).
            prompt = bytes(t - 1024 for t in ids if 1024 <= t < 1280).decode(errors="replace")
            scenario = re.search(r"resume-case-(\d+)", prompt)
            if scenario:
                case = int(scenario[1])
                call = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"
                first = {1: call.split("\n</parameter>")[0],
                         2: "</think>\n\n<tool_call>",
                         3: call + "<tool_call>",
                         4: call.replace("read_file", "unknown_file"),
                         9: "<tool_call>garbage"}.get(case, "<tool_call>")
                resumed = prompt.endswith(first)
                cap = int(fields[2])
                bias = []
                if "BIAS" in fields:
                    at = fields.index("BIAS"); count = int(fields[at + 1])
                    bias = [(int(fields[at+2+i*2]), float(fields[at+3+i*2])) for i in range(count)]
                with TRACE_LOCK:
                    RESUME_LOG.append({"case": case, "resumed": resumed, "ids": ids,
                                       "max": cap, "bias": bias, "sampled": "SAMPLE" in fields,
                                       "connection": id(conn)})
                if not resumed:
                    text = first
                    reason = "length" if case == 7 else "done"
                elif case in (5, 8):
                    text = "x" * cap
                    reason = "length"
                elif case == 6:
                    text, reason = "", "done"
                elif case == 10:
                    text, reason = "some text HALT more", "done"
                elif case == 11:
                    # Keep generating during the repair until the HTTP client
                    # disconnects. The existing cancellation trace records X.
                    cancellable(req, 616162)
                    continue
                else:
                    text = call[len(first):] if case == 1 else call[len("<tool_call>"):]
                    reason = "done"
                tokens = [1024 + b for b in text.encode()][:cap]
                for token in tokens:
                    send_line(conn, f"T {req} {token} -0.1")
                send_line(conn, f"D {req} {reason} {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")
                continue
            if 717230 <= seed <= 717251:
                # Simulate exact edits in both model formats, one UTF-8 byte per token.
                # 250/251 repeat custom XML/JSON case 8 with two live GENs.
                paired = seed in (717250, 717251)
                edit_seed = {717250: 717238, 717251: 717248}.get(seed, seed)
                if paired:
                    JSON_PAIR.wait(timeout=6)
                n = (edit_seed - 717230) % 10
                fn = "my_patch" if n == 8 else "edit_file"
                args = {"path": "demo.txt", "old_string": "private-original", "new_string": ""}
                if n == 1:
                    args["new_string"] = "replacement"
                elif n == 2:
                    args["replace_all"] = True
                elif n == 3:
                    args["file_path"] = args.pop("path")
                elif n == 4:
                    args["old_string"] = "wrong-original"
                elif n == 5:
                    args["path"] = "other.txt"
                elif n == 6:
                    args["new_string"] = "   "
                elif n == 9:
                    args["confirmed_empty_edit"] = True
                if edit_seed >= 717240:
                    block = json.dumps({"name": fn, "arguments": args})
                else:
                    params = "".join(f"<parameter={k}>\n{str(v).lower() if isinstance(v, bool) else v}\n</parameter>\n"
                                     for k, v in args.items())
                    block = f"<function={fn}>\n{params}</function>"
                answer = f"<tool_call>\n{block}\n</tool_call>"
                if n == 7:
                    answer += "\n" + answer
                tokens = [1024 + b for b in answer.encode()][:int(fields[2])]
                for pos, token in enumerate(tokens):
                    send_line(conn, f"T {req} {token} -0.1")
                    if paired and pos == len(tokens) // 2:
                        JSON_PAIR.wait(timeout=6)
                send_line(conn, f"D {req} done {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")
                continue
            # Distinct seeds let tests reconstruct raw frames independently of the
            # API. The barrier requires two simultaneous GENs, not just two clients.
            if 717200 <= seed <= 717229 or 717270 <= seed <= 717285:
                if seed in (717212, 717213, 717274):
                    JSON_PAIR.wait(timeout=6)
                payload = {"text": '中文 "quote" \\ </tool_call> }', "n": 7, "list": [False, None]}
                def obj(args, name="write"):
                    return json.dumps({"name": name, "arguments": args}, ensure_ascii=False)

                def wrap(data):
                    return "<tool_call>\n" + data + "\n</tool_call>"

                good = wrap(obj(payload))
                open_call = good.removesuffix("</tool_call>")
                bad = wrap(obj({"n": 7}))
                xml = ("<tool_call>\n<function=write>\n<parameter=text>\nxml\n</parameter>\n"
                       "</function>\n</tool_call>")
                content = {
                    0: good, 1: good + "\n" + wrap(obj({}, "ping")), 2: bad,
                    3: wrap('{"name":"write","arguments":{"text":"private-value","text":"x"}}'),
                    4: wrap(obj({}, "missing")), 5: good + bad, 6: "plain text",
                    7: json.dumps(payload, ensure_ascii=False) + "}\n</tool_call>",
                    8: obj(payload) + "\n</tool_call>", 9: xml,
                    10: good.split('中文')[0], 11: wrap(obj({"text": "ok", "n": "7"})),
                    12: good, 13: xml, 14: good + wrap(obj({}, "ping")),
                    15: wrap('{"name":"ping","arguments":{}} trailing'),
                    16: "</tool_call>" if prompt.endswith(open_call) else open_call,
                    17: good.split('中文')[0],
                    18: wrap(obj({"description": "Inspect", "code": "inspect(1);"}, "run_code")),
                    19: 'inspect(1);","description":"Inspect"}}\n</tool_call>',
                    20: 'inspect(1);"}}\n</tool_call>',
                    21: 'inspect(1);","description":"Inspect","code":"private-value"}}\n</tool_call>',
                    22: "<json_call>\n" + obj(payload) + "\n</json_call>",
                    23: json.dumps(payload, ensure_ascii=False) + "}\n</json_call>",
                    24: '<json_call>{"name":"write","arguments":{"text":"private-value","text":"x"}}</json_call>',
                    25: '<json_call>{"name":"write","arguments":{"text":"private-value"}}</tool_call>',
                    26: '<json_call>{"name":"write","arguments":{"text":"private-value"}',
                    28: '{"wrong":"private-value"}}\n</json_call>',
                    29: '<json_call>{"name":"write","arguments":{"text":"</json_call>"}}</json_call>',
                    27: '<json_call>{"name":"write","arguments":{"text":"hello"}}</json_call>\n'
                        '<json_call>{"name":"ping","arguments":{}}</json_call>',
                    70: 'notes 1.txt"}}\n</json_call>',
                    71: 'Inspect","code":"inspect(1);"}}\n</json_call>',
                    72: 'Inspect"}}\n</json_call>',
                    73: "<json_call>\n" + obj(payload) + "\n</json_call>" + good,
                    74: "<json_call>\n" + obj(payload) + "\n</json_call>",
                    75: "<json_call>\n" + obj({"spec":{"active":False},"batch":[3,1]}, "quote") + "\n</json_call>",
                    76: "<json_call>\n" + obj({"batch":[3,1],"spec":{"active":"false"}}, "quote") + "\n</json_call>",
                    77: xml.replace('parameter=text','parameter=flag').replace('\nxml\n','\nTrue\n'),
                    78: xml.replace('parameter=text','parameter=flag').replace('\nxml\n','\nFalse\n'),
                    79: xml.replace('parameter=text','parameter=flag').replace('\nxml\n','\n"true"\n'),
                    80: 'Q-107"}}\n</tool_call>',
                    81: 'Q-107","ticket":"private-value"}}\n</tool_call>',
                    82: 'Q-107","extra":1}}\n</tool_call>',
                    83: '3,"label":"G"}}\n</tool_call>',
                    84: '"3","label":"G"}}\n</tool_call>',
                    85: '3}}\n</tool_call>',
                }[seed - 717200]
                if seed == 717214:
                    content = content.split('"arguments": ', 1)[1]
                tokens = [1024 + b for b in content.encode()][:int(fields[2])]
                for pos, token in enumerate(tokens):
                    send_line(conn, f"T {req} {token} -0.1")
                    if seed in (717212, 717213, 717274) and pos == len(tokens) // 2:
                        JSON_PAIR.wait(timeout=6)  # neither lane can finish before the other is mid-call
                reason = "length" if seed == 717210 else "done"
                send_line(conn, f"D {req} {reason} {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")
                continue
            # api_tool_failure_test uses the byte-only synthetic tokenizer.
            if 717120 <= seed <= 717128:
                def edit(value):
                    return ("<tool_call>\n<function=edit>\n<parameter=new_string>\n" + value +
                            "\n</parameter>\n</function>\n</tool_call>")

                def payload(value):
                    return edit("ok").replace("</function>", "<parameter=payload>\n" +
                                              value + "\n</parameter>\n</function>")

                good = edit("")
                bad = "<tool_call>\n<function=edit>\n</function>\n</tool_call>"
                other = good.replace("function=edit", "function=other")
                variants = [good, bad, payload('[{"x":1,"\\u0078":2}]'),
                            payload('[{"x":1},{"x":2}]'), payload('[{"x":"secret-value"}]'),
                            good + bad, good + good, good.split("<function=edit>\n", 1)[1] + other,
                            edit("  文本  ")]
                tokens = [1024 + b for b in variants[seed - 717120].encode()]
                for token in tokens:
                    send_line(conn, f"T {req} {token} -0.1")
                send_line(conn, f"D {req} done {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")
                continue
            if 717100 <= seed <= 717116:
                valid = "<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"
                unknown = valid.replace("read_file", "unknown_file")
                unfinished = valid.split("</parameter>")[0]
                variants = [valid, unknown, "<tool_call>\n<function=read_file>\n</function>\n</tool_call>",
                            unfinished, unfinished, "ordinary answer", valid + unknown]
                def extra(key, value):
                    return valid.replace('</function>', '<parameter='+key+'>\n'+value+'\n</parameter>\n</function>')
                variants += [extra('count', 'oops'), extra('action', 'erase'), extra('path', 'other'),
                             extra('payload', '{"n":"secret-value"}'), extra('payload', '{"n":4}'),
                             extra('undeclared', 'x'), extra('count', '7')]
                present = ('<tool_call>\n<function=present>\n<parameter=files>\n'
                           '[{"path":"secret-value-a.docx"},{"path":"secret-value-b.html"},'
                           '{"path":"secret-value-c.xlsx","status":"completed"}]'
                           '\n</parameter>\n</function>\n</tool_call>')
                search = ('<tool_call>\n<function=web_search>\n<parameter=queries>\n'
                          '["valid query",{"query":"secret-value"}]'
                          '\n</parameter>\n</function>\n</tool_call>')
                variants += [valid + present, search, present.replace(',"status":"completed"', '')]
                tokens = [1024 + b for b in variants[seed - 717100].encode()]
                for token in tokens:
                    send_line(conn, f"T {req} {token} -0.1")
                reason = "length" if seed == 717104 else "done"
                send_line(conn, f"D {req} {reason} {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")
                continue
            if seed in (616161, 616162, 616163, 616164):
                cancellable(req, seed)
                continue

            if "424242" in fields:
                return
            if "31337" in fields:
                time.sleep(2)
            if "5150" in fields:  # aborted mid-decode (shared KV pool full)
                send_line(conn, f"T {req} 12675 -0.125")
                send_line(conn, f"D {req} error 0 0 0.0 0.0 0 0 0 0 0")
                continue
            if "9001" in fields:
                tokens = [
                    248069, 271, 248058, 198, 27, 1628, 27362, 67017, 29, 198,
                    27, 15704, 28, 8656, 29, 198, 98116, 198, 510, 15704, 29,
                    198, 27, 15704, 28, 13382, 29, 198, 18, 198, 510, 15704,
                    29, 198, 510, 1628, 29, 198, 248059,
                ]
                tokens = [(token, -0.1) for token in tokens]
            elif "9002" in fields:
                tokens = [27, 15704, 28, 41843, 29, 198, 37186, 73594, 29086,
                          198, 510, 15704, 29, 198, 510, 1628, 29, 198, 248059]
                tokens = [(token, -0.1) for token in tokens]
            elif "9003" in fields:
                tokens = [447, 67017, 29, 198, 27, 15704, 28, 8656, 29, 198,
                          98817, 198, 510, 15704, 29, 198, 510, 1628, 29, 198,
                          248059]
                tokens = [(token, -0.1) for token in tokens]
            elif n_ids <= 2:
                tokens = [(4130, -0.5), (284, -0.25)]  # " Par" + "is"
            elif 248069 in ids:
                tokens = [(12675, -0.125)]  # enable_thinking=false -> "Hi"
            else:
                tokens = [(248069, -0.75), (12675, -0.125)]  # "</think>Hi"
            for token, logprob in tokens:
                send_line(conn, f"T {req} {token} {logprob}")
            send_line(conn, f"D {req} done {n_ids} {len(tokens)} 1.0 2.0 0 0 0 0 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18730)
    parser.add_argument("--slots", type=int, default=1, help="INFO kv_slots")
    parser.add_argument("--pool", type=int, default=0,
                        help="INFO kv_pool_tokens; 0 = omit (old engine)")
    parser.add_argument("--info-file", type=Path, help="Test-only live INFO override; HANG delays INFO")
    parser.add_argument("--gen-log", type=Path, help="Save GEN lines for the sampling log test")
    args = parser.parse_args()
    global SLOTS, POOL, INFO_FILE, GEN_LOG
    SLOTS = args.slots
    POOL = args.pool
    INFO_FILE = args.info_file
    GEN_LOG = args.gen_log
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", args.port))
        server.listen(16)
        while True:
            conn, _ = server.accept()
            threading.Thread(target=handle, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
