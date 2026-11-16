"""CPU integration: runtime pinning, override writes, SSE framing and cancellation."""
import argparse,http.server,json,os,socket,subprocess,tempfile,threading,time,urllib.request,urllib.error
from pathlib import Path
from api_disconnect_test import free_port,wait_for

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--launcher',required=True);args=ap.parse_args()
    state={'overrides':{},'busy':False,'last_chat':None};cancelled=threading.Event();entered=threading.Event();checks=0
    class API(http.server.BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def answer(self,value,status=200):
            data=json.dumps(value).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def authenticated(self):
            if self.headers.get('Authorization')!='Bearer fixture-running-key':self.answer({'error':{'message':'key required'}},401);return False
            return True
        def do_GET(self):
            if self.path=='/health':return self.answer({'engine_info_ready':True,'endpoints':[],'model':'running-fixture','context':393216,'slots':2,'kv_pool':786432,'busy':state['busy'],'in_flight':int(state['busy'])})
            if not self.authenticated():return
            if self.path.startswith('/reqstat/summary'):return self.answer({'requests':2,'bad_crc':0})
            if self.path.startswith('/reqstat/tail'):return self.answer({'records':[{'req_seq':7,'prompt_tokens':8192,'cached_tokens':512,'output_tokens':16}]})
            if self.path=='/memory':return self.answer({'device_current_bytes':123,'hip_total_bytes':456})
            if self.path=='/admin/overrides':return self.answer({'overrides':state['overrides'],'admin_key_required':True,'persist_path':'fixture-only.json'})
            return self.answer({'error':{'message':'not found'}},404)
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if not self.authenticated():return
            if self.path=='/admin/overrides':
                if self.headers.get('X-Admin-Key')!='fixture-admin':return self.answer({'error':{'message':'admin required'}},401)
                state['overrides']=body;return self.answer({'overrides':body,'saved':True,'persist_path':'fixture-only.json','admin_key_required':True})
            if self.path!='/v1/chat/completions':return self.answer({},404)
            state['last_chat']=body
            if body['messages'][0]['content']=='error':return self.answer({'error':{'message':'fixture validation error'}},400)
            if body['messages'][0]['content']=='wait':
                entered.set();self.connection.settimeout(5)
                try:
                    if self.connection.recv(1)==b'':cancelled.set()
                except OSError:pass
                return
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Transfer-Encoding','chunked');self.send_header('X-Gdec-Overrides','temperature');self.end_headers()
            payload=('data: '+json.dumps({'choices':[{'delta':{'reasoning_content':'检查'}}]},ensure_ascii=False)+'\n\n'+'data: '+json.dumps({'choices':[{'delta':{'content':'正常 ✓'},'finish_reason':'stop'}]},ensure_ascii=False)+'\n\ndata: [DONE]\n\n').encode()
            # Split HTTP chunks inside UTF-8 and SSE delimiters.
            for pos in range(0,len(payload),7):
                part=payload[pos:pos+7];self.wfile.write(('%x\r\n'%len(part)).encode()+part+b'\r\n');self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n');self.wfile.flush()
    api=http.server.ThreadingHTTPServer(('127.0.0.1',0),API);thread=threading.Thread(target=api.serve_forever,daemon=True);thread.start()
    web,engine,next_port=free_port(),free_port(),free_port();base=f'http://127.0.0.1:{web}'
    def request(path,body=None,headers=None,raw=False):
        req=urllib.request.Request(base+path,None if body is None else json.dumps(body).encode(),headers or {})
        try:
            with urllib.request.urlopen(req,timeout=8) as response:
                data=response.read();return response.status,data if raw else json.loads(data),dict(response.headers)
        except urllib.error.HTTPError as e:return e.code,json.loads(e.read()),{}
    def check(ok,message):
        nonlocal checks
        assert ok,message;checks+=1
    try:
        with tempfile.TemporaryDirectory(prefix='qwenox-console-') as temp:
            root=Path(temp);(root/'service.conf').write_text(f'API_HOST="127.0.0.1"\nENGINE_HOST="127.0.0.1"\nAPI_PORT="{api.server_port}"\nENGINE_PORT="{engine}"\nAPI_KEY="fixture-running-key"\nAPI_MODEL="next-profile"\n')
            env={k:v for k,v in os.environ.items() if not k.startswith(('GDEC_','QWENOX_','API_KEY'))}
            with (root/'web.log').open('w') as log:
                child=subprocess.Popen([str(Path(args.launcher).resolve()),'--root',temp,'--host','127.0.0.1','--port',str(web),'--no-browser','--no-tray'],env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    def ready():
                        try:return request('/api/status')[1]['state']=='running'
                        except OSError:return False
                    wait_for(ready,'fixture API attached',timeout=12)
                    code,data,_=request('/api/console/requests?from=2026-11-01&to=2026-11-16&n=1000')
                    check(code==200 and data['target']['model']=='running-fixture' and data['data']['summary']['requests']==2,'history and actual model')
                    target=data['target']['id']
                    check(request('/api/console/requests?n=1001')[0]==400,'bounded history limit')
                    check(request('/api/console/requests?from=2026%0d%0atest')[0]==400,'query injection rejected')
                    check(request('/api/console/memory',headers={'Origin':'https://untrusted.invalid'})[0]==403,'origin guard')
                    check(request('/api/console/memory',headers={'Host':'untrusted.invalid'})[0]==403,'local host guard')
                    check(request('/api/console/memory')[1]['data']['device_current_bytes']==123,'memory forwarded')
                    state['busy']=True;check(request('/api/console/memory')[0]==409,'memory avoids occupied engine');state['busy']=False
                    check(request('/api/config',{'values':{'API_PORT':str(next_port),'API_KEY':'fixture-next-key'}})[0]==200,'edit next profile endpoint and key')
                    check(request('/api/console/memory')[0]==200,'runtime endpoint and credential stay pinned')
                    change={'target':target,'previous':{},'overrides':{'temperature':{'mode':'force','value':0}}}
                    check(request('/api/console/overrides',change)[0]==401,'admin key enforced')
                    check(request('/api/console/overrides',{**change,'target':'stale'})[0]==409,'stale service refused')
                    check(request('/api/console/overrides',{**change,'admin_key':'bad\r\nkey'})[0]==400,'admin header injection refused')
                    check(request('/api/console/overrides',{**change,'admin_key':'fixture-admin'})[1]['saved'],'override applied')
                    check(request('/api/console/overrides',{**change,'admin_key':'fixture-admin'})[0]==409,'stale table refused')
                    chat={'target':target,'messages':[{'role':'user','content':'short fixture'}],'max_tokens':16,'enable_thinking':False,'top_p':.9}
                    code,body,headers=request('/api/console/chat',chat,raw=True)
                    check(code==200 and '正常 ✓' in body.decode() and b'[DONE]' in body,'chunked unicode stream forwarded')
                    check(headers.get('X-Gdec-Overrides')=='temperature','override feedback forwarded')
                    check(state['last_chat']['model']=='running-fixture' and state['last_chat']['stream'] and 'target' not in state['last_chat'],'server pins model and strips wrapper')
                    check(request('/api/console/chat',{**chat,'url':'https://untrusted.invalid'})[0]==400,'no arbitrary proxy')
                    check(request('/api/console/chat',{**chat,'target':{}})[0]==409,'invalid target type')
                    check(request('/api/console/chat',{**chat,'messages':[{'role':'user','content':'error'}]})[0]==400,'upstream errors before SSE preserved')
                    pending=json.dumps({**chat,'messages':[{'role':'user','content':'wait'}]}).encode();sock=socket.create_connection(('127.0.0.1',web))
                    sock.sendall(f'POST /api/console/chat HTTP/1.1\r\nHost: 127.0.0.1:{web}\r\nContent-Length: {len(pending)}\r\n\r\n'.encode()+pending)
                    check(entered.wait(3),'cancel request reached upstream');sock.close();check(cancelled.wait(3),'browser disconnect cancels prefill promptly')
                    check(request('/api/shutdown?force=1',{})[0]==200,'clean test shutdown');child.wait(timeout=10)
                finally:
                    if child.poll() is None:child.terminate();child.wait(timeout=10)
    finally:api.shutdown();api.server_close();thread.join(timeout=3)
    print(f'PASS {checks} console bridge assertions')
if __name__=='__main__':main()
