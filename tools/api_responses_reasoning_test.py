#!/usr/bin/env python3
"""Responses backport contracts against an owned fake engine; no GPU or model."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from api_disconnect_test import free_port, make_tokenizer, wait_for
from api_regression_test import get, request

COUNT = 0
REASONING = "先检查输入。Let me check."
FUNCTION = {"type": "function", "name": "read_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


def check(ok, name, detail=None):
    global COUNT
    if not ok:
        raise AssertionError(f"{name}: {detail}")
    COUNT += 1


def frames(raw):
    # Decode every frame independently: a split multi-byte character is invalid.
    return [json.loads(line[6:].decode('utf-8')) for line in raw.split(b'\n')
            if line.startswith(b'data: {')]


def wire(port):
    with socket.create_connection(('127.0.0.1', port), timeout=2) as conn:
        conn.sendall(b'IDSLOG\n')
        return json.loads(conn.makefile('rb').readline())


@contextmanager
def server(api, slots, *, trace_dir=None, template=None):
    ep, ap = free_port(), free_port()
    while ep == ap:
        ap = free_port()
    children = []
    with tempfile.TemporaryDirectory(prefix='qwenox-responses-') as tmp:
        root = Path(tmp)
        make_tokenizer(root / 'tokenizer')
        # The 35B build also reads a template beside the synthetic vocabulary.
        (root / 'tokenizer/chat_template.jinja').write_text(
            # Mirror the request's thinking and history flags. A fixed first-message
            # template cannot exercise reasoning replay or custom tool history.
            "{% for m in messages %}"
            "{% if preserve_thinking and m.reasoning_content is defined %}"
            "{{ m.reasoning_content }}{% endif %}"
            "{{ m.content }}{% for c in m.get('tool_calls', []) %}"
            "{{ c.function.arguments.get('input', '') }}{% endfor %}<|im_end|>"
            "{% endfor %}<|im_start|>assistant\n"
            "{% if enable_thinking %}<think>{% endif %}", encoding='utf8')
        if template is not None:
            (root / 'tokenizer/chat_template.jinja').write_text(template, encoding='utf8')
        env = {k: v for k, v in os.environ.items() if not k.startswith(('GDEC_', 'QWENOX_'))}
        env.update(GDEC_API_TOKCACHE_FILE='', GDEC_API_TOKCACHE='0',
                   GDEC_API_ADMIN_KEY='', GDEC_REQSTAT='0', ROPE_FACTOR='1')
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        with ((trace_dir or root) / 'server.log').open('w+', encoding='utf8') as log:
            try:
                children.append(subprocess.Popen([
                    sys.executable, str(Path(__file__).with_name('api_fake_engine.py')),
                    '--port', str(ep), '--slots', str(slots),
                    *(['--gen-log', str(trace_dir / 'gen.log')] if trace_dir else [])], cwd=root, env=env,
                    stdout=log, stderr=log, creationflags=flags))
                def ready():
                    try:
                        wire(ep)
                        return True
                    except OSError:
                        return False
                wait_for(ready, 'fake engine')
                children.append(subprocess.Popen([
                    str(Path(api).resolve()), '--tokenizer', str(root / 'tokenizer'),
                    '--engine', f'127.0.0.1:{ep}', '--host', '127.0.0.1', '--port', str(ap),
                    '--overrides', ''], cwd=root, env=env, stdout=log, stderr=log,
                    creationflags=flags))
                base = f'http://127.0.0.1:{ap}'
                def health():
                    try:
                        return get(base, '/health')[0] == 200
                    except OSError:
                        return False
                wait_for(health, 'API', timeout=15)
                yield base, ep
            except BaseException:
                log.flush()
                log.seek(0)
                print(log.read()[-8000:], file=sys.stderr)
                raise
            finally:
                for child in reversed(children):
                    if child.poll() is None:
                        child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)


def body(case=0, stream=False, **kwargs):
    return dict(input='test', temperature=1, seed=719100 + case,
                max_output_tokens=512, enable_thinking=True, stream=stream, **kwargs)


def custom_input():
    return [
        {'type': 'custom_tool_call', 'call_id': 'call_old', 'name': 'apply_patch',
         'input': '*** Begin Patch\n日本語 "quoted" \\ path\n*** End Patch\n'},
        {'type': 'custom_tool_call_output', 'call_id': 'call_old', 'output': 'patched'},
        {'role': 'user', 'content': 'summarize'},
    ]


def checks(base, ep):
    for stream in (False, True):
        for case in (0, 1, 2, 3, 6, 7):
            payload = body(case, stream, tools=[FUNCTION])
            if case == 7:
                payload['enable_thinking'] = False
            status, mime, raw = request(base, '/v1/responses', payload)
            events = frames(raw) if stream else []
            result = events[-1]['response'] if stream else json.loads(raw)
            tag = f'{stream}/{case}'
            check(status == 200, tag + ' status', raw)
            expected = 'incomplete' if case == 3 else 'failed' if case == 6 else 'completed'
            check(result['status'] == expected, tag + ' terminal', result)
            items = result['output']
            rs = [item for item in items if item['type'] == 'reasoning']
            check(len(rs) == (0 if case == 7 else 1), tag + ' single reasoning', items)
            if rs:
                check(rs[0]['summary'] == [{'type': 'summary_text', 'text': REASONING}], tag + ' summary')
                check(rs[0]['content'] == [{'type': 'reasoning_text', 'text': REASONING}], tag + ' replay content')
            usage = result['usage']
            check(usage['input_tokens_details']['cached_tokens'] == 7, tag + ' cache usage', usage)
            rt = usage['output_tokens_details']['reasoning_tokens']
            check(rt == (0 if case == 7 else len(REASONING.encode())), tag + ' reasoning count', usage)
            check(rt <= usage['output_tokens'] and
                  usage['total_tokens'] == usage['input_tokens'] + usage['output_tokens'], tag + ' totals')
            if case in (0, 7):
                check(items[-1]['content'][0]['text'] == '42', tag + ' answer')
            if case == 1:
                check(items[-1]['type'] == 'message' and items[-1]['content'][0]['text'] == '', tag + ' empty answer')
            if case == 2:
                check(items[-1]['type'] == 'function_call' and
                      json.loads(items[-1]['arguments']) == {'path': 'a'}, tag + ' tool')
            if case == 6:
                check(result['error']['code'] == 'invalid_tool_call', tag + ' strict validation retained')
            if stream:
                check('text/event-stream' in mime, tag + ' SSE mime')
                check([e['sequence_number'] for e in events] == list(range(len(events))), tag + ' sequences')
                check(events[-1]['type'] == 'response.' + expected, tag + ' event terminal')
                terminal = [e for e in events if e['type'] in ('response.completed', 'response.failed', 'response.incomplete')]
                check(len(terminal) == 1, tag + ' single terminal')
                if rs:
                    check(''.join(e['delta'] for e in events if e['type'] == 'response.reasoning_summary_text.delta') == REASONING, tag + ' deltas')
                    done = [e for e in events if e['type'] == 'response.output_item.done']
                    check(done[0]['item'] == rs[0] and done[0]['output_index'] == 0, tag + ' ordering')
                    check(sum(e['type'] == 'response.reasoning_summary_part.done' for e in events) == 1, tag + ' reasoning closed once')
            if case == 0:
                wire(ep)
                replay = dict(payload, input=items + [{'role': 'user', 'content': 'next'}], preserve_thinking=True)
                status, _, _ = request(base, '/v1/responses', replay)
                ids = wire(ep)[-1]
                prompt = bytes(t - 1024 for t in ids if 1024 <= t < 1280).decode()
                check(status == 200 and REASONING in prompt, tag + ' reasoning replay forwarded', prompt)

        for case in (4, 5):
            status, mime, raw = request(base, '/v1/responses', body(case, stream))
            if stream and case == 4:
                events = frames(raw)
                check(status == 200 and events[-1]['type'] == 'response.failed', 'mid-stream terminal', raw)
                check(events[-1]['response']['error']['code'] == 'server_error', 'mid-stream error shape')
                check(not any(e['type'] == 'response.completed' for e in events), 'no false completion')
            else:
                check(status == (503 if case == 4 else 400) and 'application/json' in mime and
                      'error' in json.loads(raw), 'pre-stream JSON status', raw)

    wire(ep)
    payload = body(7)
    payload.update(input=custom_input(), enable_thinking=False,
                   tools=[{'type': 'custom', 'name': 'apply_patch'}])
    status, _, raw = request(base, '/v1/responses', payload)
    ids = wire(ep)[-1]
    prompt = bytes(t - 1024 for t in ids if 1024 <= t < 1280).decode()
    check(status == 200 and custom_input()[0]['input'] in prompt and 'patched' in prompt,
          'custom history preserved on wire', (raw, prompt))
    for key, value in [('input', None), ('input', 7), ('name', ''), ('call_id', '')]:
        history = custom_input()
        history[0][key] = value
        status, _, raw = request(base, '/v1/responses', dict(payload, input=history))
        check(status == 400, f'bad custom history {key}/{value}', raw)
    for item, field in ((0, 'input'), (1, 'output'), (1, 'call_id')):
        history = custom_input()
        del history[item][field]
        check(request(base, '/v1/responses', dict(payload, input=history))[0] == 400,
              'missing custom field ' + field)
    check(json.loads(get(base, '/health')[2])['in_flight'] == 0, 'slots released')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', required=True)
    parser.add_argument('--baseline')
    parser.add_argument('--slots', type=int, default=2)
    args = parser.parse_args()
    if args.baseline:
        with server(args.baseline, args.slots) as (base, _):
            result = json.loads(request(base, '/v1/responses', body())[2])
            check(not any(i['type'] == 'reasoning' for i in result['output']), 'baseline drops reasoning')
            payload = body()
            payload['input'] = custom_input()
            check(request(base, '/v1/responses', payload)[0] == 400, 'baseline rejects custom history')
    with server(args.api, args.slots) as (base, ep):
        checks(base, ep)
    print(f'PASS {COUNT} assertions (slots={args.slots})')


if __name__ == '__main__':
    main()
