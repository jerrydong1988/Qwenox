#!/usr/bin/env python3
"""Exercise JSON inside tool_call tags; public HTTP and SSE envelopes stay native."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from api_regression_test import request
from api_responses_reasoning_test import frames, server, wire

CHAT = '/v1/chat/completions'
RESP = '/v1/responses'
ARGS = {'text': '中文 "quote" \\ </tool_call> }', 'n': 7, 'list': [False, None]}
WRITE = dict(name='write', parameters={
    'type': 'object', 'required': ['text'], 'additionalProperties': False,
    'properties': {'text': {'type': 'string'}, 'n': {'type': 'integer'}, 'list': {'type': 'array'}}})
PING = dict(name='ping', parameters={'type': 'object', 'additionalProperties': False})
# Model-provided template with explicit format selection, used only by the Jinja build.
TEMPLATE = """{% if tools %}{% for t in tools %}{{ t.function.name }}{% endfor %}{% if tool_call_format == 'json' %}<tool_call>{"name":"write","arguments":{}}</tool_call>
{% else %}<tool_call><function=write></function></tool_call>{% endif %}{% endif %}
{% for m in messages %}{{ m.content }}{% for c in m.get('tool_calls', []) %}
{% if tool_call_format == 'json' %}<tool_call>{{ c.function | tojson }}</tool_call>{% endif %}
{% endfor %}{% endfor %}<|im_start|>assistant
"""


def payload(path, case, stream, **kwargs):
    tools = [dict(type='function', function=f) if path == CHAT else dict(type='function', **f)
             for f in (WRITE, PING)]
    b = dict(model='test', seed=717200 + case, temperature=0.5, enable_thinking=False,
             tools=tools, stream=stream, tool_call_format='json')
    if path == CHAT:
        b.update(messages=[{'role': 'user', 'content': 'test'}], max_tokens=1024)
    else:
        b.update(input='test', max_output_tokens=1024)
    b.update(kwargs)
    return b


def check(base, path, case, stream, expected=None, error=None, index=0, **kw):
    status, mime, raw = request(base, path, payload(path, case, stream, **kw))
    assert b'private-value' not in raw
    assert status == 200 or (error and path == CHAT and status == 502), (case, status, raw[:600])
    sse = stream and status == 200
    if sse:
        assert 'event-stream' in mime
    rows = frames(raw) if sse else [json.loads(raw)]
    terminal = rows[-1]
    if error:
        errors = [r.get('error') or r.get('response', {}).get('error') for r in rows]
        err, = [e for e in errors if e]
        assert err['code'] == 'invalid_tool_call', err
        assert err['details']['keyword'] == error and err['details']['call_index'] == index, err
        if not index:
            assert all(k not in raw for k in (b'"tool_calls"', b'"function_call"', b'arguments.delta'))
        elif sse:
            if path == CHAT:
                deltas = [t for e in rows for c in e.get('choices', [])
                          for t in c['delta'].get('tool_calls', [])]
                assert deltas and {t['index'] for t in deltas} == {0}
            else:
                added = [e for e in rows if e['type'] == 'response.output_item.added'
                         and e['item']['type'] == 'function_call']
                assert len(added) == 1
        if path == RESP:
            assert (terminal.get('response') or terminal)['status'] == 'failed'
        return
    calls = []
    if path == RESP:
        if sse:
            assert [r['sequence_number'] for r in rows] == list(range(len(rows)))
            assert terminal['type'] == ('response.incomplete' if case == 10 else 'response.completed')
            terminal = terminal['response']
        assert terminal['status'] == ('incomplete' if case == 10 else 'completed')
        for item in terminal['output']:
            if item['type'] != 'function_call':
                continue
            if sse:
                events = [r for r in rows if r.get('item_id') == item['id']]
                parts = [r['delta'] for r in events if r['type'] == 'response.function_call_arguments.delta']
                done, = [r for r in events if r['type'] == 'response.function_call_arguments.done']
                assert ''.join(parts) == done['arguments'] == item['arguments']
            calls.append((item['call_id'], item['name'], json.loads(item['arguments'])))
    else:
        choices = [c for row in rows for c in row.get('choices', [])]
        finishes = [c['finish_reason'] for c in choices if c.get('finish_reason')]
        assert finishes == ['length' if case == 10 else 'tool_calls' if expected else 'stop'], finishes
        if sse:
            assert raw.rstrip().endswith(b'[DONE]')
            grouped = {}
            for c in choices:
                for tc in c['delta'].get('tool_calls', []):
                    i, f = tc['index'], tc['function']
                    if 'name' in f:
                        assert i == len(grouped)
                        grouped[i] = [tc['id'], f['name'], '']
                    grouped[i][2] += f['arguments']
            calls = [(i, name, json.loads(args)) for i, name, args in grouped.values()]
        else:
            calls = [(c['id'], c['function']['name'], json.loads(c['function']['arguments']))
                     for c in choices[0]['message'].get('tool_calls', [])]
    assert [(n, a) for _, n, a in calls] == (expected or []), (path, case, calls)
    assert all(i for i, _, _ in calls) and len({i for i, _, _ in calls}) == len(calls)
    return calls


def prompt(ep):
    ids, = wire(ep)
    return bytes(t - 1024 for t in ids if 1024 <= t < 1280).decode()


def check_ptc(base, ep, path):
    props = {key: {'type': 'string'} for key in ('code', 'description', 'sandbox_permissions', 'justification')}
    params = dict(type='object', properties=props, required=['code', 'description'])
    fn = dict(name='run_code', parameters=params)
    chat = path == CHAT
    choice = dict(type='function', function=dict(name='run_code')) if chat else dict(type='function', name='run_code')
    tool = dict(type='function', function=fn) if chat else dict(type='function', **fn)
    args = dict(tools=[tool], strict_tool_validation=True)
    if chat:
        args['messages'] = [dict(role='system', content='Preserve this policy'), dict(role='user', content='test')]
    else:
        args['instructions'] = 'Preserve this policy'
    expected = [('run_code', {'description': 'Inspect', 'code': 'inspect(1);'})]
    prefix = '<tool_call>\n{"name":"run_code","arguments":{"code":"'
    wire(ep)
    for streaming in (False, True):
        check(base, path, 18, streaming, expected, **args)
        auto = prompt(ep)
        assert 'Preserve this policy' in auto and 'For run_code use a JSON tool call.' in auto
        assert "inspect(await tools.example({key:'value'}));" in auto
        assert not auto.endswith(prefix)
        check(base, path, 19, streaming, expected, tool_choice=choice, **args)
        assert prompt(ep).endswith(prefix)
        for case, error in ((20, 'required'), (21, 'duplicateParameter')):
            check(base, path, case, streaming, error=error, tool_choice=choice, **args)
            assert len(wire(ep)) == 1
    # Do not steer XML, tool_choice=none, or a different registry sharing the name.
    for extra in [dict(tool_call_format='xml'), dict(tool_choice='none')]:
        request(base, path, payload(path, 18, False, **args, **extra))
        assert 'For run_code use a JSON tool call.' not in prompt(ep)
    del props['sandbox_permissions']
    check(base, path, 18, False, expected, **args)
    assert 'For run_code use a JSON tool call.' not in prompt(ep)


def flash_checks(base, ep):
    for path in (CHAT, RESP):
        wire(ep)
        chat = path == CHAT
        def tool(name, keys):
            schema = dict(type='object', properties={k:dict(type='string') for k in keys},
                          required=keys, additionalProperties=False)
            fn = dict(name=name, parameters=schema)
            return dict(type='function', function=fn) if chat else dict(type='function', **fn)

        choice = dict(type='function', function=dict(name='verify')) if chat else dict(type='function', name='verify')
        registry = [tool('fetch', ['code']), tool('verify', ['ticket'])]
        previous = dict(name='fetch', arguments='{"code":"X"}')
        result = '{"ticket":"Q-107"}'
        if chat:
            history = dict(messages=[dict(role='user', content='verify'),
                dict(role='assistant', content='', tool_calls=[dict(id='1', type='function', function=previous)]),
                dict(role='tool', tool_call_id='1', content=result)])
        else:
            history = dict(input=[dict(role='user', content='verify'),
                dict(type='function_call', call_id='1', **previous),
                dict(type='function_call_output', call_id='1', output=result)])
        options = dict(history, tools=registry, strict_tool_validation=True, tool_choice=choice)
        for stream in (False, True):
            check(base, path, 80, stream, [('verify', {'ticket':'Q-107'})], **options)
            text = prompt(ep)
            assert text.endswith('{"name":"verify","arguments":{"ticket":"') and result in text
            for case, error in [(81, 'duplicateParameter'), (82, 'additionalProperties')]:
                check(base, path, case, stream, error=error, **options)
                assert len(wire(ep)) == 1
        pair = tool('verify', ['label', 'qty'])
        schema = (pair['function'] if chat else pair)['parameters']
        schema['properties']['qty']['type'] = 'integer'
        schema['required'].reverse()
        args = options | dict(tools=[pair, registry[0]])
        for stream in (False, True):
            check(base, path, 83, stream, [('verify', {'qty':3, 'label':'G'})], **args)
            assert prompt(ep).endswith('{"name":"verify","arguments":{"qty":')
            for bad, reason in [(84,'type'), (85,'required')]:
                check(base, path, bad, stream, error=reason, **args)
                assert len(wire(ep)) == 1
        for other in [dict(strict_tool_validation=False), dict(tools=registry[1:]),
                      dict(tools=[registry[0],tool('verify',['unsafe<key'])])]:
            request(base, path, payload(path, 80, False, **(options | other)))
            assert prompt(ep).endswith('{"name":"verify","arguments":')
        # Compact schema serialization must not lose fields, change order,
        # or alter the bytes of the preceding result.
        six = payload(path, 0, False)['tools'] + registry + [tool('quote', ['item']), tool('audit', ['id'])]
        for serial in (True, False, True):
            check(base, path, 0, serial, [('write', ARGS)], tools=six, strict_tool_validation=True,
                  parallel_tool_calls=not serial, **history)
            rendered = prompt(ep)
            definitions = rendered.split('<tools>')[1].split('</tools>')[0].strip().splitlines()
            assert len(definitions) == 6 and result in rendered
            assert [json.loads(line)['function']['name'] for line in definitions] == [
                'write','ping','fetch','verify','quote','audit']
            assert ('"name":"write"' in definitions[0]) == serial
            assert json.loads(definitions[0])['function']['parameters'] == WRITE['parameters']
        ptc = tool('run_code', ['description','code'])
        props = (ptc['function'] if chat else ptc)['parameters']['properties']
        props.update(sandbox_permissions=dict(type='string'), justification=dict(type='string'))
        messages = dict(messages=[dict(role='system',content='policy'),dict(role='user',content='read')]) if chat else dict(instructions='policy')
        for full in (True,False):
            if not full:
                del props['justification']
            b = payload(path, 9, False, tools=[ptc], **messages)
            del b['tool_call_format']
            request(base,path,b)
            implicit = prompt(ep)
            request(base,path,b | dict(tool_call_format='xml'))
            assert implicit == prompt(ep)
            assert ('preserve it verbatim' in implicit) == full
            assert ('Do not show a Markdown example' in implicit) == full
            assert ('exactly the requested statement' in implicit) == full
            prior = dict(name='run_code', arguments='{"code":"inspect(1);","description":"Inspect"}')
            if chat:
                follow = dict(messages=b['messages'] + [
                    dict(role='assistant', content='', tool_calls=[dict(id='x', type='function', function=prior)]),
                    dict(role='tool', tool_call_id='x', content='1')])
            else:
                follow = dict(input=[dict(role='user', content='test'),
                    dict(type='function_call', call_id='x', **prior),
                    dict(type='function_call_output', call_id='x', output='1')])
            request(base, path, b | follow)
            after = prompt(ep)
            assert ('Do not show a Markdown example' in after) == full
            assert ('preserve it verbatim' in after) == full
            forced = dict(type='function', name='run_code')
            if chat:
                forced = dict(type='function', function=dict(name='run_code'))
            request(base, path, b | dict(tool_choice=forced))
            assert ('Do not show a Markdown example' in prompt(ep)) == full
            request(base, path, b | dict(tool_choice='none'))
            assert 'Do not show a Markdown example' not in prompt(ep)


def checks(base, ep):
    good = [('write', ARGS)]
    xml = [('write', {'text': 'xml'})]
    for path in (CHAT, RESP):
        check_ptc(base, ep, path)
        wire(ep)
        explicit = payload(path, 9, False, tool_call_format='xml')
        del explicit['tool_call_format']
        assert request(base, path, explicit)[0] == 200
        default_prompt = prompt(ep)
        check(base, path, 9, False, xml, tool_call_format='xml')
        assert prompt(ep) == default_prompt and '<function=' in default_prompt
        check(base, path, 0, False, good)
        instructions = prompt(ep)
        assert '<tool_call>' in instructions and '"arguments"' in instructions and '<function=' not in instructions
        # Round trip assistant history; arguments must not turn into a quoted JSON string.
        old = {'name': 'write', 'arguments': '{"text":"history-unique"}'}
        if path == CHAT:
            history = dict(messages=explicit['messages'] + [
                dict(role='assistant', content='', tool_calls=[dict(type='function', id='old', function=old)]),
                dict(role='tool', tool_call_id='old', content='done'), dict(role='user', content='next')])
        else:
            history = dict(input=[dict(role='user', content='start'),
                                  dict(type='function_call', call_id='old', **old),
                                  dict(type='function_call_output', call_id='old', output='done'),
                                  dict(role='user', content='next')])
        check(base, path, 0, False, good, **history)
        previous = prompt(ep).split('<tool_call>')[-1].split('</tool_call>')[0]
        assert json.loads(previous)['arguments'] == {'text': 'history-unique'}, previous
        for invalid in ('yaml', 1, None, {}):
            assert request(base, path, payload(path, 0, False, tool_call_format=invalid))[0] == 400
        assert not wire(ep)
        for stream in (False, True):
            check(base, path, 0, stream, good, strict_tool_validation=True)
            check(base, path, 1, stream, good + [('ping', {})])
            check(base, path, 1, stream, error='parallel_tool_calls', index=1, parallel_tool_calls=False)
            check(base, path, 6, stream, tool_choice='none')
            check(base, path, 10, stream)
            wire(ep)
            check(base, path, 16, stream, good)
            assert len(wire(ep)) == 2  # exactly one continuation for a missing closing tag
            check(base, path, 17, stream, error='framing')
            assert len(wire(ep)) == 1  # an unfinished string cannot be safely resumed
            check(base, path, 3, stream, error='duplicateParameter')
            assert len(wire(ep)) == 1
            choice = dict(type='function', name='write')
            if path == CHAT:
                choice = dict(type='function', function=dict(name='write'))
            wire(ep)
            check(base, path, 7, stream, good, tool_choice=choice)
            forced_prompt = prompt(ep)
            assert forced_prompt.endswith('<tool_call>\n{"name":"write","arguments":')
            assert 'ping' not in forced_prompt and 'write' in forced_prompt
            check(base, path, 8, stream, good, tool_choice='required')
            required_prompt = prompt(ep)
            assert required_prompt.endswith('<tool_call>\n') and 'ping' in required_prompt
            check(base, path, 14, stream, error='tool_choice', index=1, tool_choice=choice)
            for case, keyword in [(2, 'required'), (3, 'duplicateParameter'), (4, 'unknownTool'),
                                  (5, 'required'), (9, 'framing'), (11, 'type'), (15, 'framing')]:
                check(base, path, case, stream, error=keyword, index=int(case == 5))
            check(base, path, 0, stream, error='framing', tool_call_format='xml',
                  strict_tool_validation=True)
    msg = dict(model='test', messages=[dict(role='user', content='test')], max_tokens=512,
               tool_call_format='json')
    assert request(base, '/v1/messages', msg)[0] == 400
    # Both requests have to be inside the fake engine at the same time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for first, second in [(CHAT, RESP), (RESP, CHAT), (CHAT, CHAT), (RESP, RESP)]:
            for a, b in [(False, False), (True, True), (False, True), (True, False)]:
                left = pool.submit(check, base, first, 12, a, good, strict_tool_validation=True)
                right = pool.submit(check, base, second, 13, b, xml, tool_call_format='xml')
                assert left.result()[0][0] != right.result()[0][0]
    print('PASS JSON and XML, Chat/Responses, SSE, history, invalid frames, 16 concurrent pairs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--api', required=True)
    ap.add_argument('--jinja', action='store_true')
    args = ap.parse_args()
    if args.jinja:
        with server(args.api, 2) as (base, ep):
            assert request(base, CHAT, payload(CHAT, 0, False))[0] == 400
            assert not wire(ep)
        from qwen4_dual_regression import run_dual
        run_dual(args.api)
        xml_only = '{# tool_call_format #}<tool_call><function=write></function></tool_call>'
        with server(args.api, 2, template=xml_only) as (base, ep):
            assert request(base, RESP, payload(RESP, 0, False))[0] == 400
            assert not wire(ep)
    with server(args.api, 2, template=TEMPLATE if args.jinja else None) as (base, ep):
        checks(base, ep)
        if not args.jinja:
            flash_checks(base, ep)
