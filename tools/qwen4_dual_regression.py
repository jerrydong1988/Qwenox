"""Offline model-side framing tests for the opt-in 35B renderer."""
import json

from concurrent.futures import ThreadPoolExecutor
from api_json_tools_test import CHAT, RESP, ARGS, check, prompt, payload, request, server, wire
from pathlib import Path
from qwen4_dual_template import MARKER, build


def run_dual(api, template=None):
    directory = Path(__file__).resolve().parents[1] / 'data' / 'qwen4-35b-dual'
    source = template or (directory / 'chat_template.jinja').read_text(encoding='utf8')
    assert source.startswith(MARKER)
    try:
        build(source)
    except ValueError:
        pass
    else:
        raise AssertionError('Applied overlay twice')
    with server(api, 2, template=source) as (base, ep):
        for path in (CHAT, RESP):
            wire(ep)
            named = dict(type='function', name='write')
            if path == CHAT:
                named = dict(type='function', function=dict(name='write'))
            default = payload(path, 9, False)
            del default['tool_call_format']
            assert request(base, path, default)[0] == 200
            original = prompt(ep)
            check(base, path, 9, False, [('write', {'text': 'xml'})], tool_call_format='xml')
            assert prompt(ep) == original and '<json_call>' not in original
            for stream in (False, True):
                check(base, path, 22, stream, [('write', ARGS)], strict_tool_validation=True)
                assert '<json_call>' in prompt(ep)
                check(base, path, 23, stream, [('write', ARGS)], tool_choice=named)
                header = prompt(ep)
                assert header.endswith('<json_call>\n{"name":"write","arguments":')
                assert 'ping' not in header
                check(base, path, 29, stream, [('write', {'text': '</json_call>'})])
                check(base, path, 27, stream, [('write', {'text': 'hello'}), ('ping', {})])
                wire(ep)
                for case, keyword in [(0, 'framing'), (9, 'framing'), (24, 'duplicateParameter'),
                                      (25, 'framing'), (26, 'framing')]:
                    check(base, path, case, stream, error=keyword)
                    assert len(wire(ep)) == 1
                check(base, path, 73, stream, error='framing', index=1)
                check(base, path, 28, stream, tool_choice=named, error='required', strict_tool_validation=True)
                wire(ep)
            boolean = dict(name="write", parameters=dict(type="object", required=["flag"],
                           properties={"flag": {"type": "boolean"}}, additionalProperties=False))
            tool = dict(type="function", function=boolean) if path == CHAT else dict(type="function", **boolean)
            for stream in (False, True):
                opts = dict(tools=[tool], strict_tool_validation=True, tool_call_format="xml")
                for case, value in [(77, True), (78, False)]:
                    result = check(base, path, case, stream, [("write", {"flag": value})], **opts)
                    assert result[0][2]["flag"] is value
                    assert "Boolean parameters" in prompt(ep)
                check(base, path, 79, stream, error="type", **opts)
                wire(ep)
            # Auto selection with multiple schemas. Vary registry, property
            # and required order independently of the generated argument order.
            registry = payload(path, 22, False)['tools']
            schema = dict(type='object', properties={
                'batch': dict(type='array', items=dict(type='integer')),
                'spec': dict(type='object', properties={'active': dict(type='boolean')},
                             required=['active'], additionalProperties=False)},
                required=['spec', 'batch'], additionalProperties=False)
            for name in ('quote', 'reserve', 'verify'):
                fn = dict(name=name, parameters=schema)
                registry.append(dict(type='function', function=fn) if path == CHAT
                                else dict(type='function', **fn))
            reminder = 'Use <json_call> and </json_call> around each call.'
            for reverse in (False, True):
                if reverse:
                    registry.reverse()
                    schema['properties'] = dict(reversed(list(schema['properties'].items())))
                    schema['required'].reverse()
                check(base, path, 22, reverse, [('write', ARGS)], tools=registry,
                      tool_choice='auto', strict_tool_validation=True)
                assert prompt(ep).count(reminder) == 1
                expected = [('quote', {'batch': [3, 1], 'spec': {'active': False}})]
                check(base, path, 75, reverse, expected, tools=registry, strict_tool_validation=True)
                check(base, path, 76, reverse, error='type', tools=registry, strict_tool_validation=True)
                wire(ep)
                check(base, path, 9, reverse, [('write', {'text': 'xml'})],
                      tools=registry, tool_call_format='xml')
                assert reminder not in prompt(ep)
                check(base, path, 9, reverse, error='framing', tools=registry)
                wire(ep)
            system = dict(messages=[dict(role='system',content='Use allowed tools'),
                                    dict(role='user',content='probe')]) if path == CHAT else dict(instructions='Use allowed tools')
            for name, keys, continuation, answer in [
                    ('read', ['file_path'], 70, {'file_path':'notes 1.txt'}),
                    ('run_code', ['description','code'], 71, {'description':'Inspect','code':'inspect(1);'})]:
                params = dict(type='object', required=keys, additionalProperties=False,
                              properties={key:dict(type='string') for key in keys})
                fn = dict(name=name, parameters=params)
                tool = dict(type='function', function=fn) if path == CHAT else dict(type='function', **fn)
                choice = (dict(type='function', function=dict(name=name)) if path == CHAT
                          else dict(type='function', name=name))
                options = dict(tools=[tool], tool_choice=choice, strict_tool_validation=True, **system)
                for streaming in (False, True):
                    check(base, path, continuation, streaming, [(name,answer)], **options)
                    assert prompt(ep).endswith('{"' + keys[0] + '":"')
                    if name == 'run_code':
                        check(base, path, 72, streaming, error='required', **options)
                        wire(ep)
            args = dict(text='中 "q" \\ \n</json_call><|im_end|>', data=[False, None, 7, {'key': 'v'}])
            calls = [dict(name='write', arguments=json.dumps(args)), dict(name='ping', arguments='{}')]
            if path == CHAT:
                history = dict(messages=[dict(role='user', content='start'),
                    dict(role='assistant', content='', tool_calls=[
                        dict(id=k, type='function', function=f) for k, f in zip(('a','b'), calls)]),
                    dict(role='tool', tool_call_id='b', content='receipt_B'),
                    dict(role='tool', tool_call_id='a', content='receipt_A'),
                    dict(role='user', content='next')])
            else:
                history = dict(input=[dict(role='user', content='start'),
                    *[dict(type='function_call', call_id=k, **f) for k,f in zip(('a','b'),calls)],
                    dict(type='function_call_output', call_id='b', output='receipt_B'),
                    dict(type='function_call_output', call_id='a', output='receipt_A'),
                    dict(role='user', content='next')])
            check(base, path, 23, True, [('write', ARGS)], tool_choice=named, **history)
            text = prompt(ep)
            assert reminder not in text
            assert text.index('receipt_A') < text.index('receipt_B')
            past = [json.loads(chunk.split('</json_call>')[0])
                    for chunk in text.split('<json_call>')[-3:-1]]
            assert past == [dict(name='write', arguments=args), dict(name='ping', arguments={})]
            # After tool outputs the model must be able to answer normally.
            key = 'messages' if path == CHAT else 'input'
            turn = history[key][:-1]
            check(base, path, 22, True, [('write', ARGS)], tools=registry, **{key: turn})
            followup = prompt(ep)
            assert reminder not in followup
            assert followup.index('receipt_A') < followup.index('receipt_B')
            # The five-function contract must reject XML, not repair or dispatch it.
            check(base, path, 9, True, error='framing', tools=registry, strict_tool_validation=True)
            assert len(wire(ep)) == 1
        with ThreadPoolExecutor(max_workers=2) as pool:
            for stream in (True, False):
                first = pool.submit(check, base, CHAT, 74, stream, [('write', ARGS)])
                second = pool.submit(check, base, RESP, 13, not stream,
                                     [('write', {'text': 'xml'})], tool_call_format='xml')
                assert first.result()[0][0] != second.result()[0][0]
    print('PASS 35B dual template, named JSON, typed history, ordering and strict failures')
