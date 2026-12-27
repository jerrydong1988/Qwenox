"""Real metadata, advisory saves and native dry-run admission.

Use a complete isolated runtime and sanitized Flash HGN/GGUF conf fixtures.
No inference request or GPU process should be started by this test.
"""
import argparse,json,os,re,shutil,socket,subprocess,tempfile,urllib.request,urllib.error
from pathlib import Path
from api_disconnect_test import free_port,wait_for

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--launcher',required=True);ap.add_argument('--start',required=True)
    ap.add_argument('--build',required=True);ap.add_argument('--conf',nargs=2,required=True);args=ap.parse_args()
    web,ep,port=free_port(),free_port(),free_port();base=f'http://127.0.0.1:{web}'
    def call(path,body=None):
        req=urllib.request.Request(base+path,None if body is None else json.dumps(body).encode(),{'Content-Type':'application/json'})
        try:r=urllib.request.urlopen(req,timeout=20)
        except urllib.error.HTTPError as e:r=e
        with r:return r.status,json.load(r)
    env={k:v for k,v in os.environ.items() if not k.startswith(('GDEC_','QWENOX_'))}
    with tempfile.TemporaryDirectory(prefix='qwenox-memory-http-') as temporary:
        root=Path(temporary);os.symlink(Path(args.build).resolve(),root/'build',target_is_directory=True)
        shutil.copy2(args.start,root/'start_win.exe')
        secret='fixture-memory-secret'
        (root/'service.conf').write_text(f'API_PORT="{port}"\nENGINE_PORT="{ep}"\nAPI_KEY="{secret}"\n')
        with (root/'test.log').open('wb') as log:
            child=subprocess.Popen([str(Path(args.launcher).resolve()),'--root',str(root),'--no-browser','--no-tray','--port',str(web)],env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                def ready():
                    try:return call('/api/config')[0]==200
                    except OSError:return False
                wait_for(ready,'memory web',timeout=15)
                for source in args.conf:
                    text=Path(source).read_text(encoding='utf8')
                    vals=dict(re.findall(r'^([A-Z0-9_]+)="(.*)"$',text,re.M));vals.pop('API_KEY',None)
                    wv=re.search(r'# start_win: weights=(\w+)',text)[1]
                    vals.update(MAX_CONTEXT='524288',PARALLEL='2',KV_POOL_MODE='auto')
                    before=(root/'service.conf').read_bytes()
                    code,plan=call('/api/memory-plan',{'weights_ver':wv,'values':vals})
                    assert code==200 and plan['available'] and plan['allowed'] and not plan['within_arena_budget'] and plan['required_gib']>95
                    assert (root/'service.conf').read_bytes()==before
                    assert call('/api/memory-plan',{'weights_ver':wv,'values':{'API_KEY':'fixture-not-echoed'}})[0]==400
                    assert call('/api/config',{'weights_ver':wv,'values':vals,'replace_profile':True})[0]==200
                    cfg=call('/api/config')[1];assert cfg['values']['KV_POOL_TOKENS']=='1048576' and cfg['memory']['allowed'] and not cfg['memory']['within_arena_budget']
                    assert secret not in json.dumps(cfg) and cfg['api_key_set']
                    assert call('/api/profiles',{'name':'1M '+wv,'data':dict(vals,weights_ver=wv)})[0]==200
                    assert call('/api/profiles')[1]['profiles']['1M '+wv]['KV_POOL_TOKENS']=='1048576'
                    # Complete runtime; --check exercises startup planning,
                    # emits the arena warning and permits the 1M configuration.
                    for p in (ep,port):
                        with socket.socket() as connection:assert connection.connect_ex(('127.0.0.1',p))!=0
                    result=subprocess.run([str(root/'start_win.exe'),'--check'],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=20)
                    assert result.returncode==0 and b'Memory warning:' in result.stdout
                    assert secret.encode() not in result.stdout
                    assert not list((root/'data').glob('memory-ipc-*'))
                call('/api/shutdown?force=1',{});child.wait(timeout=10)
            finally:
                if child.poll() is None:child.terminate();child.wait(timeout=10)
                # unlink only our temporary directory symlink, never its target.
                (root/'build').rmdir()
    print('PASS HGN/GGUF 1M read-only planning, save/reload, profile persistence and native warning without hard rejection')

if __name__=='__main__':main()
