"""Packaged helper integration in an isolated user profile and runtime root."""
import argparse,json,os,shutil,subprocess,time,urllib.request,urllib.error
from pathlib import Path
from api_disconnect_test import free_port,wait_for
import harness_sync_test as fixtures
import harness_sync as sync

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launcher',required=True);parser.add_argument('--helper',required=True);args=parser.parse_args()
    web,engine,api=free_port(),free_port(),free_port();fixtures.URL=f'http://127.0.0.1:{api}/v1'
    case=fixtures.SyncTests();case.setUp();root=case.root
    try:
        (root/'build').mkdir();shutil.copy2(args.helper,root/'build/qwenox-harness-sync.exe')
        weight=root/'model.hgn';weight.write_bytes(b'HGN1'+b'\0'*36+b'Qwen3.8-27B-p1-d2'.ljust(64,b'\0'))
        conf={'MODEL_FILE':str(weight),'API_MODEL':fixtures.MODEL,'ENGINE_HOST':'127.0.0.1','API_HOST':'127.0.0.1','ENGINE_PORT':str(engine),'API_PORT':str(api),'MAX_CONTEXT':'262144','PARALLEL':'1','KV_PAGED':'0','KV_POOL_TOKENS':'0','PREFILL_CHUNK':'512'}
        (root/'service.conf').write_text('\n'.join(k+'="'+v+'"' for k,v in conf.items())+'\n# start_win: weights=v1\n')
        env=os.environ.copy();env['USERPROFILE']=str(case.home)
        def request(path,body=None,host=None):
            headers={'Content-Type':'application/json'}
            if host:headers.update(Host=host,Origin='http://'+host)
            req=urllib.request.Request(f'http://127.0.0.1:{web}'+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
            try:
                with urllib.request.urlopen(req,timeout=60) as r:return r.status,json.load(r)
            except urllib.error.HTTPError as e:return e.code,json.load(e)
        with (root/'web.log').open('w') as log:
            child=subprocess.Popen([str(Path(args.launcher).resolve()),'--root',str(root),'--host','127.0.0.1','--port',str(web),'--no-browser','--no-tray'],env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                def ready():
                    try:return request('/api/config')[0]==200
                    except OSError:return False
                wait_for(ready,'test launcher',timeout=15)
                assert request('/api/harness/preview',{},host='untrusted.invalid')[0]==403
                code,p=request('/api/harness/preview',{});assert code==200,p
                assert len([c for c in p['clients'] if c['available']])==7 and fixtures.SECRET not in json.dumps(p)
                apply={'desired':p['desired'],'clients':list(sync.FILES),'fingerprints':{c['id']:c.get('fingerprint') for c in p['clients']}}
                stale={**apply,'desired':{**p['desired'],'context':8192}}
                assert request('/api/harness/apply',stale)[0]==409
                code,r=request('/api/harness/apply',apply);assert code==200 and r['ok'],r
                assert Path(r['backup']).is_relative_to(root) and (Path(r['backup'])/'restore.ps1').is_file()
                code,p=request('/api/harness/preview',{});assert code==200 and all(c['status']=='current' for c in p['clients'] if c['id']!='cursor')
                assert request('/api/harness/apply',apply)[0]==409
                assert not list((root/'data').glob('harness-ipc-*'))
                for client in ['octop','copilot','opencode']:
                    restored=subprocess.run([str(root/'build/qwenox-harness-sync.exe'),'--restore',r['backup'],'--client',client],env=env,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
                    assert restored.returncode==0,restored.stdout+restored.stderr
                    assert sync.inspect(client,case.desired,case.home)[0]['status']=='ready'
                request('/api/shutdown',{});child.wait(timeout=10)
                print('PASS packaged sync preview/apply/conflict/backup/restore/IPC isolation')
            finally:
                if child.poll() is None:child.terminate();child.wait(timeout=10)
    finally:case.tearDown()
if __name__=='__main__':main()
