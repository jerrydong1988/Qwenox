"""Build an opt-in Qwen4-35B template from an installed XML template."""
import argparse
from hashlib import sha256
from pathlib import Path


SOURCES = {
    'fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f',
    '50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78',
}
MARKER = '{# qwenox:qwen4-dual-v1 #}'
SELECT = "{%- if tool_call_format is defined and tool_call_format == 'json' -%}"
HEADER = r"""{%- set single = tools | length == 1 and not (qwenox_ptc is defined and qwenox_ptc) -%}
{%- if single -%}
    {%- set params = tools[0].function.get('parameters') -%}
    {%- if params is mapping and params.get('properties') is mapping and params.properties | length == 1 -%}
        {%- set single = false -%}
    {%- endif -%}
{%- endif -%}
{%- if single -%}{{- '<tools>\n' -}}{%- endif -%}
{%- for tool in tools -%}
    {{- tool | tojson -}}
    {{- '\n' -}}
{%- endfor -%}
{%- if single -%}{{- '</tools>' -}}{%- endif -%}
{%- if qwenox_ptc is defined and qwenox_ptc -%}
    {%- if qwenox_ptc_auto is defined and qwenox_ptc_auto -%}
        {{- '\nUse JSON for every tool call. Do not use XML function or parameter tags. Use exactly the two keys "name" and "arguments". Example:\n' -}}
    {%- else -%}
    {{- '\nTo invoke a function respond with one JSON block like this:\n' -}}
    {%- endif -%}
    {{- '<json_call>\n{"name":"run_code","arguments":{"description":"Describe the operation","code":"inspect(await tools.example({key: 1}));"}}\n</json_call>' -}}
{%- else -%}
    {{- '\nUse JSON for every tool call. Do not use XML function or parameter tags. Use exactly the two keys "name" and "arguments". Example:\n' -}}
    {{- '<json_call>\n{"name":"example","arguments":{"key":"value"}}\n</json_call>' -}}
{%- endif -%}"""
HISTORY = r"""{%- if arguments is not mapping -%}
    {{- raise_exception('Expected an argument object.') -}}
{%- endif -%}
{{- '<json_call>\n' -}}
{{- {'name':name,'arguments':arguments} | tojson | replace('<', '\\u003c') -}}
{{- '\n</json_call>' -}}"""


XML_BOOLEAN = r"""{%- set flags = namespace(boolean=false) -%}
{%- for item in tools -%}
    {%- set params = item.function.get('parameters') -%}
    {%- if params is mapping and params.get('properties') is mapping -%}
        {%- for key, field in params.properties | items -%}
            {%- if field is mapping and field.get('type') == 'boolean' -%}
                {%- set flags.boolean = true -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endfor -%}
{%- if flags.boolean -%}
    {{- '\nBoolean parameters must be lowercase JSON literals without quotes. Example:\n<parameter=flag>\ntrue\n</parameter>\nUse false for a negative boolean. Never use True, False, 1 or 0.' -}}
{%- endif -%}"""


def build(source):
    """Keep the model's message, reasoning, media and result ordering logic."""
    source = source.replace('\r\n', '\n')
    if sha256(source.encode()).hexdigest() not in SOURCES:
        raise ValueError('Unsupported Qwen4-35B template revision')

    return _compose(source)


def _compose(source):
    def branch(start, stop, alternate):
        nonlocal source
        i = source.index(start)
        j = source.index(stop, i)
        source = (source[:i] + SELECT + '\n' + alternate + '\n{%- else -%}\n' +
                  source[i:j].rstrip() + '\n{%- endif -%}\n' + source[j:])

    branch(r"{{- '# Tools", '{%- endmacro -%}',
           r"{{- '# Tools\n\nYou have access to these functions:\n' -}}" + '\n' + HEADER)
    # Extend only the XML branch of the tool header.
    end = source.index('{%- endif -%}\n{%- endmacro -%}', source.index('{%- macro render_tools('))
    source = source[:end] + XML_BOOLEAN + '\n' + source[end:]
    branch(r"{{- '<tool_call>\n<function=' ~ name", '{%- endfor -%}\n{%- endmacro -%}', HISTORY)
    # The full PTC system prompt can be several thousand tokens. Repeat
    # the static output contract only at the last user boundary. Do not
    # insert a message or alter the user's literal data or tool results.
    user = r"{{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}"
    if source.count(user) != 1:
        raise ValueError('Unsupported user message layout')
    source = source.replace(user, r"""{%- if loop.last and role == 'user' and qwenox_ptc_auto is defined and qwenox_ptc_auto -%}
    {{- '<|im_start|>user\n' + render_content(message.get('content')) -}}
    {{- '\n\nOutput format: if calling run_code, return exactly one JSON object between <json_call> and </json_call> tags. Use both code and description. Do not emit XML. Example:\n<json_call>\n{"name":"run_code","arguments":{"description":"Describe the operation","code":"inspect(await tools.example({key: 1}));"}}\n</json_call><|im_end|>\n' -}}
{%- elif loop.last and role == 'user' and add_generation_prompt and tools and tools | length > 1 and tool_call_format is defined and tool_call_format == 'json' -%}
    {{- '<|im_start|>user\n' + render_content(message.get('content')) -}}
    {{- '\n\nUse <json_call> and </json_call> around each call. Never use XML. The only allowed format is:\n<json_call>\n{"name":"example","arguments":{"key":"value"}}\n</json_call><|im_end|>\n' -}}
{%- else -%}""" + user + "{%- endif -%}", 1)
    notice = '{#- Modified for Qwenox. Optional JSON calls and typed history. See NOTICE. -#}'
    return MARKER + '\n{# qwenox:xml-boolean-v1 #}\n' + notice + '\n' + source.rstrip('\n') + r"""
{%- if add_generation_prompt and qwenox_ptc is defined and qwenox_ptc and not qwenox_ptc_auto and effort == 'off' -%}
    {{- '\n\n' -}}
{%- endif -%}""" + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original chat_template.jinja')
    parser.add_argument('output', type=Path, help='New file in a separate tokenizer directory')
    args = parser.parse_args()
    output = build(args.source.read_text(encoding='utf8')).encode()
    with args.output.open('xb') as f:
        f.write(output)
    print(sha256(output).hexdigest())
