"""CPU-only API authentication contract, including streaming and rotation."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

from api_disconnect_test import free_port, make_tokenizer, wait_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api', required=True)
    args = parser.parse_args()
    binary = str(Path(args.api).resolve())
    fake = str(Path(__file__).with_name('api_fake_engine.py').resolve())
    ep, ap = free_port(), free_port()
    base = f'http://127.0.0.1:{ap}'
    key, rotated, admin = 'fixture-API._~+/=123', 'fixture-rotated-456', 'fixture-admin-789'
    count = 0
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

    def check(condition, name):
        nonlocal count
        assert condition, name
        count += 1

    def request(path, body=None, headers=None, method=None):
        payload = body if isinstance(body, bytes) else None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=payload, headers=headers or {}, method=method)
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def ready():
        try:
            return request('/health')[0] == 200
        except OSError:
            return False

    def engine_state():
        with socket.create_connection(('127.0.0.1', ep), timeout=2) as conn:
            conn.sendall(b'TESTSTATE\n')
            with conn.makefile('rb') as reader:
                return json.loads(reader.readline())

    with tempfile.TemporaryDirectory(prefix='qwenox-auth-') as temp:
        root = Path(temp)
        make_tokenizer(root / 'tokenizer')
        env = dict(os.environ, GDEC_API_TOKCACHE_FILE='', GDEC_API_TOKCACHE='0', GDEC_REQSTAT='0',
                   GDEC_API_ADMIN_KEY=admin, ROPE_FACTOR='1')
        with (root / 'test.log').open('w+b') as log:
            engine = subprocess.Popen([sys.executable, fake, '--port', str(ep), '--slots', '2'],
                                      cwd=root, stdout=log, stderr=log, creationflags=flags)
            api = None
            try:
                def engine_ready():
                    try:
                        engine_state()
                        return True
                    except OSError:
                        return False
                wait_for(engine_ready, 'fake engine')

                def start(value, cors=None):
                    nonlocal api
                    if api:
                        api.terminate()
                        api.wait(timeout=5)
                    child_env = dict(env, GDEC_API_KEY=value)
                    child_env.pop('QWENOX_API_CORS', None)
                    if cors is not None:
                        child_env['QWENOX_API_CORS'] = cors
                    api = subprocess.Popen([binary, '--tokenizer', str(root / 'tokenizer'),
                                            '--engine', f'127.0.0.1:{ep}', '--host', '127.0.0.1',
                                            '--port', str(ap), '--overrides', ''],
                                           cwd=root, env=child_env,
                                           stdout=log, stderr=log, creationflags=flags)
                    wait_for(ready, 'API ready', timeout=10)

                start(key)
                for path in ['/', '/dashboard', '/health']:
                    status, _, body = request(path)
                    check(status == 200 and key.encode() not in body, 'public shell/health ' + path)
                check(json.loads(request('/health')[2])['api_key_required'], 'health declares authentication')
                before = engine_state()
                protected = ['/v1/models', '/memory', '/cache', '/reqstat/summary', '/reqstat/tail',
                             '/metrics/live', '/admin/overrides']
                posts = ['/v1/completions', '/v1/chat/completions', '/v1/messages',
                         '/v1/messages/count_tokens', '/v1/tokenize', '/v1/detokenize',
                         '/v1/responses', '/admin/overrides']
                origin = {'Origin': 'https://client.example'}
                def preflight(path, method):
                    return request(path, method='OPTIONS', headers={**origin,
                        'Access-Control-Request-Method': method,
                        'Access-Control-Request-Headers': 'authorization, content-type, x-api-key, anthropic-version'})
                for path in ['/v1/models'] + [p for p in posts if p.startswith('/v1/')]:
                    method = 'GET' if path == '/v1/models' else 'POST'
                    code, h, data = preflight(path, method)
                    check(code == 204 and not data and h.get('Content-Length') is None and
                          h.get('Access-Control-Allow-Origin') == '*' and h.get('Access-Control-Allow-Methods') == method,
                          'registered preflight '+path)
                    check({'authorization', 'content-type', 'x-api-key', '*'} <=
                          {v.strip().lower() for v in h.get('Access-Control-Allow-Headers','').split(',')},
                          'browser SDK headers '+path)
                for path,method in [('/admin/overrides','POST'),('/metrics/live','GET'),('/unknown','GET'),
                                    ('/v1/models','POST'),('/v1/chat/completions','DELETE')]:
                    code,h,_ = preflight(path,method)
                    check(code != 204 and 'Access-Control-Allow-Origin' not in h, 'preflight stays scoped '+path)
                code,h,_ = request('/v1/models',headers=origin)
                check(code == 401 and h.get('Access-Control-Allow-Origin') == '*' and 'WWW-Authenticate' in h,
                      'browser can read authentication errors')
                check('Access-Control-Allow-Origin' not in request('/metrics/live',headers=origin)[1],
                      'management response stays same-origin')
                for path in protected + posts + ['/future-route']:
                    status, headers, raw = request(path, b'invalid JSON' if path in posts else None)
                    check(status == 401 and json.loads(raw)['error']['code'] == 'invalid_api_key', 'deny missing ' + path)
                    check('Bearer' in headers['WWW-Authenticate'] and headers['Cache-Control'] == 'no-store', '401 headers ' + path)
                for headers in [{}, {'Authorization': 'Bearer wrong'}, {'Authorization': 'Basic ' + key},
                                {'X-API-Key': key + 'x'}, {'Authorization': 'Bearer ' + key[:-1]}]:
                    status, _, raw = request('/v1/models?api_key=' + key, headers=headers)
                    check(status == 401 and key.encode() not in raw, 'invalid headers/query cannot authenticate')
                check(request('/health', method='POST')[0] == 401, 'health exception only GET')
                check(engine_state() == before, 'unauthorized requests never reach inference')
                for headers in [{'Authorization': 'Bearer ' + key}, {'X-API-Key': key}, {'Authorization': 'bearer ' + key}]:
                    check(request('/v1/models', headers=headers)[0] == 200, 'valid credential accepted')
                headers = {**origin, 'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}
                payload = {'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8, 'enable_thinking': False}
                for stream in [False, True]:
                    status, response_headers, raw = request('/v1/chat/completions', dict(payload, stream=stream), headers)
                    check(status == 200 and b'Hi' in raw, 'authenticated inference ' + str(stream))
                    check(response_headers.get_all('Access-Control-Allow-Origin') == ['*'], 'CORS on JSON/SSE')
                    if stream:
                        check('event-stream' in response_headers['Content-Type'] and b'[DONE]' in raw, 'authenticated SSE completes')
                check(request('/v1/chat/completions', b'{', headers)[0] == 400, 'authorized normal validation unchanged')
                check(request('/metrics/live', headers=headers)[0] == 200, 'authenticated metrics')
                check(request('/admin/overrides', {}, headers)[0] == 401, 'API key does not replace admin key')
                check(request('/admin/overrides', {}, dict(headers, **{'X-Admin-Key': admin}))[0] == 200, 'both API and admin keys accepted')
                start(rotated)
                check(request('/v1/models', headers=headers)[0] == 401, 'old key rejected after restart')
                check(request('/v1/models', headers={'X-API-Key': rotated})[0] == 200, 'rotated key accepted')
                start(key, cors='')
                check(preflight('/v1/models','GET')[0] == 204, 'empty configuration uses keyed default')
                start('')
                check(request('/v1/models')[0] == 200, 'unset key preserves open API')
                check(not json.loads(request('/health')[2])['api_key_required'], 'health declares open mode')
                check(request('/v1/chat/completions', payload)[0] == 200, 'unset key inference still works')
                check('Access-Control-Allow-Origin' not in request('/v1/models', headers=origin)[1] and
                      preflight('/v1/models','GET')[0] == 405, 'open API defaults to same-origin')
                start('', cors='1')
                check(preflight('/v1/models','GET')[0] == 204 and
                      request('/v1/models',headers=origin)[1].get('Access-Control-Allow-Origin') == '*',
                      'open API explicit browser opt-in')
                start(key, cors='0')
                check(preflight('/v1/models','GET')[0] == 401 and
                      'Access-Control-Allow-Origin' not in request('/v1/models',headers=headers)[1],
                      'keyed API explicit browser opt-out')
                log.flush()
                log.seek(0)
                logged = log.read()
                check(all(value.encode() not in logged for value in [key, rotated, admin]), 'credentials absent from logs')
            finally:
                for child in [api, engine]:
                    if child is not None and child.poll() is None:
                        child.terminate()
                        child.wait(timeout=5)
    print(f'PASS {count} API authentication assertions')


if __name__ == '__main__':
    main()
