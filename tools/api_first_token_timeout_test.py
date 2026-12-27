"""CPU integration: configurable first-token deadlines, progress and pooled slots."""
import argparse,concurrent.futures,json,os,socketserver,subprocess,tempfile,threading,time
from pathlib import Path
from api_disconnect_test import free_port,make_tokenizer,wait_for
from api_regression_test import get,request

class Engine(socketserver.StreamRequestHandler):
    def handle(self):
        cancel=threading.Event();lock=threading.Lock()
        def send(line):
            with lock:self.wfile.write((line+'\n').encode())
        def generate(req,n):
            started=time.monotonic()
            try:
                while time.monotonic()-started<1.7:
                    if cancel.wait(.1):return
                    send(f'P {req} 0 0 0 {n} 0 {(time.monotonic()-started)*1000}')
                send(f'T {req} 12675')
                send(f'D {req} done {n} 1 1700 0 0 0 0 0 0')
            except OSError:pass
        try:
            while raw:=self.rfile.readline():
                f=raw.decode().split()
                if f[0]=='INFO':send('I 1 0 262144 8 1 1 0 0 0 2 262144 0 1 524288')
                elif f[0]=='PING':send('PONG')
                elif f[0]=='CSTAT':send('C 2 0 0 0')
                elif f[0]=='GEN':
                    n=int(f[4+int(f[3])]);threading.Thread(target=generate,args=(f[1],n),daemon=True).start()
                elif f[0]=='X':cancel.set()
        except OSError:pass
        finally:cancel.set()

class Server(socketserver.ThreadingTCPServer):daemon_threads=True

def main():
    p=argparse.ArgumentParser();p.add_argument('--api',required=True);args=p.parse_args();binary=str(Path(args.api).resolve())
    clean={k:v for k,v in os.environ.items() if not k.startswith('GDEC_')}
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    for invalid in ['0','-1','86401','1.5','nan','3x']:
        result=subprocess.run([binary],env=clean|{'GDEC_API_FIRST_TOKEN_TIMEOUT_S':invalid},capture_output=True,creationflags=flags,timeout=10)
        assert result.returncode==2 and b'GDEC_API_FIRST_TOKEN_TIMEOUT_S' in result.stderr
    with Server(('127.0.0.1',0),Engine) as engine,tempfile.TemporaryDirectory(prefix='qwenox-first-timeout-') as tmp:
        threading.Thread(target=engine.serve_forever,daemon=True).start();root=Path(tmp);make_tokenizer(root/'tokenizer')
        for setting,expected in [(None,1800),('',1800),('1',1),('3',3),('86400',86400)]:
            port=free_port();base=f'http://127.0.0.1:{port}'
            env=clean|{'GDEC_API_TOKCACHE_FILE':'','GDEC_API_TOKCACHE':'0','GDEC_REQSTAT':'0'}
            if setting is not None:env['GDEC_API_FIRST_TOKEN_TIMEOUT_S']=setting
            with (root/'api.log').open('w+') as log:
                child=subprocess.Popen([binary,'--tokenizer',str(root/'tokenizer'),'--engine',f'127.0.0.1:{engine.server_address[1]}','--host','127.0.0.1','--port',str(port),'--overrides',''],cwd=root,env=env,stdout=log,stderr=log,creationflags=flags)
                try:
                    def ready():
                        try:return get(base,'/health')[0]==200
                        except OSError:return False
                    wait_for(ready,'API startup',timeout=10)
                    health=json.loads(get(base,'/health')[2])
                    assert health['slots']==2 and health['timeouts']=={'first_token_s':expected,'between_tokens_s':300}
                    with concurrent.futures.ThreadPoolExecutor(2) as pool:
                        started=time.monotonic()
                        futures=[pool.submit(request,base,'/v1/completions',{'prompt':'hello','temperature':0,'max_tokens':8}) for _ in range(2)]
                        values=[f.result(timeout=8) for f in futures];elapsed=time.monotonic()-started
                    if expected==1:
                        assert all(v[0]==504 for v in values),values
                        assert .8<=elapsed<1.65,elapsed
                    else:
                        assert all(v[0]==200 and json.loads(v[2])['choices'][0]['text']=='Hi' for v in values),values
                    wait_for(lambda:json.loads(get(base,'/health')[2])['in_flight']==0,'slots released')
                    print('PASS timeout',repr(setting),'effective',expected,'both slots',[v[0] for v in values],flush=True)
                finally:child.terminate();child.wait(timeout=10)
        engine.shutdown()
    print('PASS invalid values; default preserved; progress does not extend deadline; longer wait succeeds')
if __name__=='__main__':main()
