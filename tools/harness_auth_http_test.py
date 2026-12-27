"""Packaged key synchronization, key-rotation guard and credential-based probes.

All configuration files and the single Windows BYOK test entry are disposable.
"""
import argparse
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
import uuid

from api_disconnect_test import free_port, wait_for
import harness_sync as h
import harness_sync_test as fixtures


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launcher',required=True);parser.add_argument('--helper',required=True);args=parser.parse_args()
    mode={'key':'fixture-saved-one'};observed=[]
    class API(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,value):
            data=json.dumps(value).encode();self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            if self.path=='/health':
                self.reply({'engine_info_ready':True,'endpoints':[],'model':fixtures.MODEL,'context':262144,'api_key_required':True});return
            if self.headers.get('Authorization')!='Bearer '+mode['key']:self.send_error(401);return
            observed.append(self.path)
            if self.path=='/v1/models':self.reply({'data':[{'id':fixtures.MODEL}]})
            else:self.reply({})
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            if self.headers.get('Authorization')!='Bearer '+mode['key']:self.send_error(401);return
            observed.append(self.path);self.reply({'choices':[{'message':{'content':'QWENOX_OK'}}]})
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),API);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    fixtures.URL=f'http://127.0.0.1:{server.server_port}/v1'
    case=fixtures.SyncTests();case.setUp();root=case.root;web=free_port();engine=free_port();provider=str(uuid.uuid4());child=None
    try:
        with h.database(case.home/h.FILES['copilot'][1]) as db:
            db.execute('UPDATE model_providers SET id=?',(provider,));db.execute('UPDATE provider_models SET provider_id=?',(provider,))
        assert h.credentials.STORE.read(provider) is None
        h.credentials.STORE.write(provider,fixtures.SECRET)
        (root/'build').mkdir();shutil.copy2(args.helper,root/'build/qwenox-harness-sync.exe')
        weight=root/'model.hgn';weight.write_bytes(b'HGN1'+b'\0'*36+b'Qwen3.8-27B-p1-d2'.ljust(64,b'\0'))
        config={'MODEL_FILE':str(weight),'API_MODEL':fixtures.MODEL,'ENGINE_HOST':'127.0.0.1','API_HOST':'127.0.0.1','ENGINE_PORT':str(engine),'API_PORT':str(server.server_port),'MAX_CONTEXT':'262144','PARALLEL':'2','KV_PAGED':'1','KV_POOL_MODE':'shared','KV_POOL_TOKENS':'262144','PREFILL_CHUNK':'512','API_KEY':mode['key']}
        (root/'service.conf').write_text('\n'.join(k+'="'+v+'"' for k,v in config.items())+'\n# start_win: weights=v1\n')
        env={k:v for k,v in os.environ.items() if not k.startswith(('GDEC_','QWENOX_')) and k!='API_KEY'};env['USERPROFILE']=str(case.home)
        def request(path,body=None,origin=None):
            headers={'Content-Type':'application/json'}
            if origin:headers['Origin']=origin
            req=urllib.request.Request(f'http://127.0.0.1:{web}'+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
            try:response=urllib.request.urlopen(req,timeout=120)
            except urllib.error.HTTPError as error:response=error
            with response:return response.status,json.load(response)
        def ready():
            try:return request('/api/status')[1]['state']=='running'
            except OSError:return False
        def preview():
            code,p=request('/api/harness/preview',{'sync_api_key':True});assert code==200,p
            assert all(secret not in json.dumps(p) for secret in [mode['key'],fixtures.SECRET])
            return p
        def application(p):return {'desired':p['desired'],'clients':list(h.FILES),'fingerprints':{c['id']:c.get('fingerprint') for c in p['clients']}}
        with (root/'launcher.log').open('w+b') as log:
            def start():
                nonlocal child
                child=subprocess.Popen([str(Path(args.launcher).resolve()),'--root',str(root),'--host','127.0.0.1','--port',str(web),'--no-browser','--no-tray'],env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
                wait_for(ready,'launcher observes API',timeout=15)
            start()
            before=preview();stale=application(before)
            assert request('/api/config',{'values':{'API_KEY':'fixture-saved-two'}})[0]==200
            assert request('/api/harness/apply',stale)[0]==409
            fresh=preview();apply=application(fresh)
            code,error=request('/api/harness/apply',apply);assert code==409 and 'API key' in error['error']['message'],error
            assert request('/api/harness/verify',{'desired':fresh['desired'],'clients':list(h.FILES)})[0]==409
            # Restart management and the synthetic service together to apply the new key.
            request('/api/shutdown?force=1',{});child.wait(timeout=10);mode['key']='fixture-saved-two';start()
            assert request('/api/harness/apply',apply)[0]==409  # new session revision
            fresh=preview();apply=application(fresh)
            mode['key']='fixture-external-api-still-old'
            assert request('/api/harness/apply',apply)[0]==409  # health alone is insufficient
            mode['key']='fixture-saved-two'
            code,result=request('/api/harness/apply',apply);assert code==200 and result['ok'],result
            assert h.credentials.STORE.read(provider)==mode['key']
            assert mode['key'] not in json.dumps(result)
            assert not list((root/'data').glob('harness-ipc-*'))
            fresh=preview();assert all(c['status']=='current' for c in fresh['clients'] if c['id']!='cursor')
            verify={'desired':fresh['desired'],'clients':list(h.FILES)}
            assert request('/api/harness/verify',verify,origin='https://untrusted.invalid')[0]==403
            code,verified=request('/api/harness/verify',verify);assert code==200 and verified['ok'],verified
            assert len(verified['results'])==7 and observed.count('/v1/chat/completions')==7
            restored=subprocess.run([str(root/'build/qwenox-harness-sync.exe'),'--restore',result['backup'],'--client','copilot'],env=env,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            assert restored.returncode==0 and h.credentials.STORE.read(provider)==fixtures.SECRET
            request('/api/shutdown?force=1',{});child.wait(timeout=10)
            log.flush();log.seek(0);logged=log.read();assert all(k.encode() not in logged for k in [mode['key'],fixtures.SECRET])
            print('PASS packaged credential sync, native Windows store, rotation/stale guards, 7 client probes, scoped rollback, redaction and IPC cleanup')
    finally:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=10)
        h.credentials.STORE.write(provider,None)
        server.shutdown();server.server_close();thread.join(timeout=3);case.tearDown()


if __name__=='__main__':main()
