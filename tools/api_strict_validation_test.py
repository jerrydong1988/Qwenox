#!/usr/bin/env python3
"""Opt-in strict validation. Uses isolated CPU fixtures, no real models."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from api_regression_test import request
from api_responses_reasoning_test import frames, server

CHAT = '/v1/chat/completions'
RESP = '/v1/responses'
MSG = '/v1/messages'
SCHEMA = {
    'type': 'object', 'required': ['new_string'], 'additionalProperties': False,
    'properties': {
        'new_string': {'type': 'string'},
        'payload': {'type': 'array', 'items': {
            'type': 'object', 'required': ['x'], 'properties': {'x': {'type': 'integer'}}}}
    }
}


def body(path, case, stream=False, schema=SCHEMA, names=('edit',), **kwargs):
    tools = []
    for name in names:
        fn = dict(name=name, parameters=schema)
        if path == CHAT:
            tools.append(dict(type='function', function=fn))
        elif path == RESP:
            tools.append(dict(type='function', **fn))
        else:
            tools.append(dict(name=name, input_schema=schema))
    data = dict(model='test', tools=tools, seed=717120 + case, temperature=0.7,
                stream=stream, strict_tool_validation=True)
    if path == RESP:
        data.update(input='test', max_output_tokens=1024, enable_thinking=False)
    else:
        data.update(messages=[dict(role='user', content='test')], max_tokens=1024)
        if path == CHAT:
            data.update(enable_thinking=False)
        else:
            data.update(thinking={'type': 'disabled'})
    return {**data, **kwargs}


def definitions(base):
    for schema, keyword in [
        ({'pattern': 'x'}, 'pattern'), ({'type': 'unknown'}, 'type'),
        ({'type': ['integer', 'integer']}, 'type'), ({'oneOf': []}, 'oneOf'),
        ({'anyOf': [{'type': 'integer'}, {'$ref': '#/x'}]}, '$ref'),
        ({'additionalProperties': 2}, 'schema'), ({'enum': []}, 'enum'),
        ({'required': ['x', 'x']}, 'required'), ({'nullable': 'true'}, 'nullable')
    ]:
        for path in (CHAT, RESP, MSG):
            status, _, raw = request(base, path, body(path, 0, schema={
                'type': 'object', 'properties': {'new_string': schema}}))
            assert status == 400, (status, raw)
            err = json.loads(raw)['error']
            assert err['code'] == 'invalid_tool_schema', err
            d = err['details']
            assert d['keyword'] == keyword and d['tool'] == 'edit' and d['tool_index'] == 0, d
            assert '.properties.new_string' in d['path'], d
    for path in (CHAT, RESP, MSG):
        status, _, raw = request(base, path, body(path, 0, names=('edit', 'edit')))
        assert status == 400 and b'duplicateTool' in raw, raw
        assert request(base, path, body(path, 0, strict_tool_validation='true'))[0] == 400


def result(base, path, case, stream, keyword=None, location=None, index=0, **kw):
    status, _, raw = request(base, path, body(path, case, stream, **kw))
    assert b'secret-value' not in raw, (path, case)
    rows = frames(raw) if stream and status == 200 else [json.loads(raw)]
    errors = [e.get('error') or e.get('response', {}).get('error') for e in rows]
    errors = [e for e in errors if e]
    if keyword:
        assert len(errors) == 1, (path, case, status, raw[:1200])
        assert errors[0]['code'] == 'invalid_tool_call', errors
        if path == RESP:
            assert status == 200 and (rows[-1].get('response') or rows[-1])['status'] == 'failed'
        elif not stream:
            assert status == 502, (path, status)
        d = errors[0]['details']
        assert d['keyword'] == keyword and d['call_index'] == index, d
        if location:
            assert d['path'] == location, d
        if not index:
            for part in (b'"tool_calls"', b'"function_call"', b'"tool_use"', b'arguments.delta'):
                assert part not in raw, (path, case, part)
    else:
        assert status == 200 and not errors, (path, case, raw[:600])
        assert b'new_string' in raw, (path, case, raw[:600])
        if stream:
            if path == CHAT:
                assert any(c.get('finish_reason') == 'tool_calls' for e in rows for c in e.get('choices', []))
            elif path == RESP:
                assert rows[-1]['type'] == 'response.completed'
            else:
                assert rows[-1]['type'] == 'message_stop'
        if not stream:
            if path == CHAT:
                args = json.loads(rows[0]['choices'][0]['message']['tool_calls'][0]['function']['arguments'])
            elif path == RESP:
                args = json.loads(next(x['arguments'] for x in rows[0]['output'] if x['type'] == 'function_call'))
            else:
                args = next(x['input'] for x in rows[0]['content'] if x['type'] == 'tool_use')
            assert args['new_string'] == {0: '', 3: 'ok', 8: '  文本  '}[case], args
            if case == 3:
                assert args['payload'] == [{'x': 1}, {'x': 2}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', required=True)
    args = ap.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with server(args.api, 2, trace_dir=root) as (base, _):
            definitions(base)
            gen = root / 'gen.log'
            assert not gen.exists() or not gen.stat().st_size, 'bad schema reached engine'
            for path in (CHAT, RESP, MSG):
                for stream in (False, True):
                    for case in (0, 3, 8):
                        result(base, path, case, stream)
                    result(base, path, 1, stream, 'required', '$.new_string')
                    result(base, path, 2, stream, 'duplicateParameter', '$.payload[0].x')
                    result(base, path, 4, stream, 'type', '$.payload[0].x')
                    result(base, path, 5, stream, 'required', '$.new_string', 1)
                    result(base, path, 0, stream, 'unknownTool', names=('other',))
                    result(base, path, 3, stream, 'additionalProperties', '$.payload',
                           schema={**SCHEMA, 'properties': {'new_string': {'type': 'string'}}})
                    result(base, path, 8, stream, 'enum', '$.new_string',
                           schema={'properties': {'new_string': {'type': 'string', 'enum': ['x']}}})
                    result(base, path, 0, stream, 'const', '$.new_string',
                           schema={'properties': {'new_string': {'type': 'string', 'const': 'x'}}})
                    result(base, path, 0, stream, 'anyOf', '$.new_string',
                           schema={'properties': {'new_string': {'anyOf': [{'type': 'integer'},
                                                                           {'type': 'null'}]}}})
                    if path == MSG:
                        result(base, path, 6, stream, 'parallel_tool_calls', index=1,
                               tool_choice={'type': 'auto', 'disable_parallel_tool_use': True})
                    else:
                        result(base, path, 6, stream, 'parallel_tool_calls', index=1,
                               parallel_tool_calls=False)
                        result(base, path, 7, stream, 'tool_choice', index=1,
                               names=('edit', 'other'), tool_choice={'type': 'function', 'name': 'edit'})
            # An existing client using function.strict must still work without the opt-in.
            compat = body(CHAT, 0, schema={'type': 'object', 'pattern': 'unused'})
            del compat['strict_tool_validation']
            compat['tools'][0]['function']['strict'] = True
            assert request(base, CHAT, dict(compat, strict_tool_validation=False))[0] == 200
            for flag in (None, 0):
                assert request(base, CHAT, dict(compat, strict_tool_validation=flag))[0] == 400
            with ThreadPoolExecutor(max_workers=2) as pool:
                ok = pool.submit(request, base, CHAT, compat)
                result(base, CHAT, 2, True, 'duplicateParameter')
                assert ok.result()[0] == 200
        assert 'secret-value' not in (root / 'server.log').read_text(errors='replace')
    print('PASS strict validation, schema preflight, no invalid tool deltas, mixed modes')


if __name__ == '__main__':
    main()
