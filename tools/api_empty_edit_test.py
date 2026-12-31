#!/usr/bin/env python3
"""Empty replacements must not escape through streaming, replay, or another request."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from api_json_tools_test import TEMPLATE
from api_regression_test import request
from api_responses_reasoning_test import frames, server, wire
from api_strict_validation_test import CHAT, RESP, MSG, body

CONFIRM = dict(tool='edit_file', path='demo.txt', old_string='private-original')
SCHEMA = {
    'type': 'object',
    'properties': {key: {'type': 'string'} for key in ('path', 'file_path', 'old_string', 'new_string')},
    'required': ['old_string', 'new_string']
}
SCHEMA['properties']['replace_all'] = {'type': 'boolean'}


def check_edit(base, path, fmt, stream, case, confirmed, expected, strict=False):
    name = 'my_patch' if case == 8 else 'edit_file'
    b = body(path, case, stream, schema=SCHEMA, names=(name,), tool_call_format=fmt,
             seed=(717240 if fmt == 'json' else 717230) + case, strict_tool_validation=strict)
    if confirmed:
        b['confirmed_empty_edit'] = CONFIRM
    status, _, raw = request(base, path, b)
    rows = frames(raw) if stream and status == 200 else [json.loads(raw)]
    errors = [err for x in rows if (err := x.get('error') or x.get('response', {}).get('error'))]
    if expected is None:
        err, = errors
        assert err['code'] == 'invalid_tool_call', err
        assert err['details'] == {'path': '$.new_string', 'tool': name,
                                  'keyword': 'emptyReplacement', 'call_index': int(case == 7)}, err
        assert 'private-original' not in json.dumps(err)
        if case != 7:
            assert b'private-original' not in raw
            for marker in (b'"tool_calls"', b'"function_call"', b'"tool_use"', b'arguments.delta',
                           b'input_json_delta'):
                assert marker not in raw, (case, marker)
        if path == RESP:
            assert (rows[-1].get('response') or rows[-1])['status'] == 'failed'
        elif not stream:
            assert status == 502
        return
    assert status == 200 and not errors, (path, case, errors)
    if path == CHAT:
        if stream:
            args = json.loads(''.join(t['function']['arguments'] for x in rows for c in x['choices']
                                      for t in c['delta'].get('tool_calls', [])))
        else:
            args = json.loads(rows[0]['choices'][0]['message']['tool_calls'][0]['function']['arguments'])
    elif path == RESP:
        response = rows[-1]['response'] if stream else rows[0]
        args = json.loads(next(x['arguments'] for x in response['output'] if x['type'] == 'function_call'))
    elif stream:
        args = json.loads(''.join(x['delta']['partial_json'] for x in rows
                                  if x.get('delta', {}).get('type') == 'input_json_delta'))
    else:
        args = next(x['input'] for x in rows[0]['content'] if x['type'] == 'tool_use')
    assert args['new_string'] == expected and args['old_string'] == CONFIRM['old_string'], args


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', required=True)
    args = parser.parse_args()
    with server(args.api, 2, template=TEMPLATE) as (base, ep):
        for path in (CHAT, RESP, MSG):
            for invalid in (True, None, {}, dict(CONFIRM, path=''), dict(CONFIRM, tool='absent'),
                            dict(CONFIRM, replace_all=True), dict(CONFIRM, old_string='')):
                payload = body(path, 0, names=('edit_file',), schema=SCHEMA,
                               confirmed_empty_edit=invalid)
                assert request(base, path, payload)[0] == 400
        assert not wire(ep), 'invalid confirmations reached inference'
        for path in (CHAT, RESP, MSG):
            for fmt in (['xml'] if path == MSG else ['xml', 'json']):
                for stream in (False, True):
                    for strict in (False, True):
                        for case, approved, expected in (
                            (0, False, None), (0, True, ''), (1, False, 'replacement'),
                            (2, True, None), (3, True, ''), (4, True, None), (5, True, None),
                            (6, False, '   '), (7, True, None), (8, False, None), (9, True, None)
                        ):
                            check_edit(base, path, fmt, stream, case, approved, expected, strict)
        wire(ep)
        check_edit(base, CHAT, 'json', False, 0, True, '')
        check_edit(base, CHAT, 'json', False, 0, False, None)
        one, two = wire(ep)
        assert one == two, 'confirmation must not be rendered in the prompt'
        with ThreadPoolExecutor(max_workers=2) as pool:
            for fmt in ('xml', 'json'):
                yes = pool.submit(check_edit, base, CHAT, fmt, True, 0, True, '')
                no = pool.submit(check_edit, base, RESP, fmt, True, 0, False, None)
                yes.result()
                no.result()
    print('PASS empty replacement: schema preflight, 220 edit cases, prompt isolation and concurrent requests')


if __name__ == '__main__':
    main()
