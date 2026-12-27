"""Secret persistence, global scope and native forwarding, without a GPU model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from api_disconnect_test import free_port, wait_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launcher', required=True)
    parser.add_argument('--start', required=True)
    args = parser.parse_args()
    count = 0
    port, ep, ap = free_port(), free_port(), free_port()
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    env = {k:v for k,v in os.environ.items() if not k.startswith(('GDEC_', 'QWENOX_')) and k != 'API_KEY'}
    base = f'http://127.0.0.1:{port}'
    key = 'fixture-save._~+/=123'

    def check(condition, name):
        nonlocal count
        assert condition, name
        count += 1

    def request(path, body=None):
        req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            response = urllib.request.urlopen(req, timeout=5)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    with tempfile.TemporaryDirectory(prefix='qwenox-launcher-auth-') as temp:
        root = Path(temp)
        config = root / 'service.conf'
        config.write_text(f'API_HOST="127.0.0.1"\nAPI_PORT="{ap}"\nENGINE_PORT="{ep}"\n')
        with (root / 'launcher.log').open('w+b') as log:
            child = subprocess.Popen([str(Path(args.launcher).resolve()), '--root', str(root), '--no-browser',
                                      '--no-tray', '--host', '127.0.0.1', '--port', str(port)],
                                     env=env, stdout=log, stderr=log, creationflags=flags)
            try:
                def ready():
                    try: return request('/api/config')[0] == 200
                    except OSError: return False
                wait_for(ready, 'launcher', timeout=10)
                check(not request('/api/config')[1]['api_key_set'], 'unset default')
                status, response = request('/api/config', {'values': {'API_KEY': key}})
                check(status == 200 and key not in json.dumps(response), 'save does not echo key')
                cfg = request('/api/config')[1]
                check(cfg['api_key_set'] and cfg['values']['API_KEY'] == '' and key not in json.dumps(cfg), 'read is masked')
                check(key in config.read_text(), 'key persisted locally')
                for value in ['new secret', 'x\nsecret', 'x\rsecret', 'x"secret', '$(secret)', 'x`secret', 'x'*257]:
                    before = config.read_bytes()
                    status, response = request('/api/config', {'values': {'API_KEY': value}})
                    check(status == 400 and value not in json.dumps(response), 'invalid key rejected without echo')
                    check(config.read_bytes() == before, 'invalid save leaves config unchanged')
                for weight in ['v1', 'v2', 'gguf']:
                    status, _ = request('/api/config', {'weights_ver': weight, 'replace_profile': True,
                                                      'values': {'API_MODEL': 'test-' + weight}})
                    check(status == 200 and key in config.read_text(), 'profile switch keeps global key ' + weight)
                for reserved in ['API_KEY', 'GDEC_API_KEY']:
                    status, response = request('/api/profiles', {'name': 'Secret forbidden',
                                                                'data': {'weights_ver': 'v2', reserved: key}})
                    check(status == 400 and key not in json.dumps(response), 'credential forbidden in profile ' + reserved)
                for value in ['a', 'a'*256, 'replacement._~+/=-key']:
                    check(request('/api/config', {'values': {'API_KEY': value}})[0] == 200, 'valid key accepted')
                    check(request('/api/config')[1]['values']['API_KEY'] == '', 'replacement remains masked')
                check(request('/api/config', {'values': {'API_KEY': ''}})[0] == 200, 'explicit clear accepted')
                check(not request('/api/config')[1]['api_key_set'], 'clear disables credential')
                request('/api/shutdown?force=1', {})
                child.wait(timeout=10)
                check(child.returncode == 0, 'clean launcher exit')
                log.flush();log.seek(0)
                check(key.encode() not in log.read(), 'key absent from launcher logs')
            finally:
                if child.poll() is None:
                    child.terminate();child.wait(timeout=5)

        # Native --check only tests configuration/environment construction.
        # Stub artifacts satisfy existence checks; no inference is launched.
        shutil.copy2(args.start, root / 'start_win.exe')
        for directory in ['build/rocblas/library', 'build/hipblaslt/library', 'tokenizer']:
            (root / directory).mkdir(parents=True, exist_ok=True)
        for file in ['build/qwenox-engine-win.exe', 'build/qwenox-win.exe', 'model.hgn', 'tokenizer/tokenizer.json']:
            (root / file).write_bytes(b'fixture')
        config.write_text(f'API_PORT="{ap}"\nENGINE_PORT="{ep}"\nMODEL_FILE="model.hgn"\nNGRAM_FILE="model.hgn"\n'
                          f'MTP_FILE=""\nVISION_FILE=""\nTOKENIZER_DIR="tokenizer"\nAPI_KEY="{key}"\nQWENOX_API_CORS="0"\n')
        result = subprocess.run([str(root / 'start_win.exe'), '--check'], env=env, cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15, creationflags=flags)
        check(result.returncode != 0 and b'Model memory estimate unavailable:' in result.stdout, 'native check rejects unreadable weight metadata')
        check(b'GDEC_API_KEY=<redacted>' in result.stdout and key.encode() not in result.stdout, 'native key forwarding redacted')
        check(b'runtime QWENOX_API_CORS=0' in result.stdout, 'native launcher forwards browser policy')
    print(f'PASS {count} launcher credential assertions')


if __name__ == '__main__':
    main()
