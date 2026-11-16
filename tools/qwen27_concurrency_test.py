"""Live shared-pool admission, cancellation and request-isolation checks.

Requires a two-slot Qwen27 service with pool capacity equal to per-request context.
Actual input never exceeds 8192 tokens; large output budgets only reserve pages,
and the holding request is cancelled during its first prefill chunks.
"""
import argparse,json,socket,time
from spec_validation.protocol_validation import Wire,parse_info

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=18880);ap.add_argument('--mode',type=int,default=1);args=ap.parse_args()
 def wire():return Wire('127.0.0.1',args.port,120)
 def status():
  with wire() as c:return list(map(int,c.control('CSTAT').split()[1:]))
 def check(name,ok,detail=None):
  assert ok,(name,detail);print(json.dumps({'test':name,'pass':True,'detail':detail}),flush=True)
 with wire() as c:info=parse_info(c.control('INFO'))
 check('two-slots',info['kv_slots']==2,info)
 ids=[1,2,3,4,5,6,7,8]*1024
 def send(c,req,tokens,budget):
  c.send(' '.join(map(str,['GEN',req,budget,0,len(tokens),*tokens,args.mode,'PROGRESS'])))
 def progress(c):
  while True:
   p=c.read().split()
   if p[0]=='P' and int(p[3])>0:return
   assert p[0]!='D',p
 def drain(c):
  tokens=[]
  while True:
   p=c.read().split()
   if p[0]=='T':tokens.append(int(p[2]))
   if p[0]=='D':return tokens,p
 def queued():
  for _ in range(100):
   s=status()
   if s[1]==1 and s[2]==1:return s
   time.sleep(.025)
  raise AssertionError(('expected shared-pool wait',s))
 with wire() as reference:expected=reference.generate([1,2,3,4],args.mode,16)['tokens']
 with wire() as holder,wire() as waiting,wire() as survivor:
  send(holder,1,ids,info['ctx']-len(ids)+1);progress(holder)
  send(waiting,2,ids,info['ctx']-len(ids)+1);check('pool-pressure-queues',queued()[2]==1)
  t=time.monotonic();waiting.send('X 2');tokens,done=drain(waiting)
  check('queued-cancel',not tokens and done[2]=='cancel' and time.monotonic()-t<2,done)
  send(survivor,3,[1,2,3,4],16);queued()
  holder.send('X 1');_,done=drain(holder);check('prefill-cancel',done[2]=='cancel',done)
  tokens,done=drain(survivor);check('pages-reclaimed-after-cancel',tokens==expected and done[2]=='length',done)
 with wire() as holder,wire() as survivor:
  send(holder,4,ids,info['ctx']-len(ids)+1);progress(holder)
  send(survivor,5,[1,2,3,4],16);queued()
  holder.sock.shutdown(socket.SHUT_RDWR)
  tokens,done=drain(survivor);check('disconnect-releases-reservation',tokens==expected and done[2]=='length',done)
 # Both requests fit: cancelling prefill must not reset the other slot's state.
 with wire() as cancelled,wire() as survivor:
  send(cancelled,6,ids,64);progress(cancelled)
  send(survivor,7,[1,2,3,4],16)
  for _ in range(100):
   if status()[1]==2:break
   time.sleep(.01)
  else:raise AssertionError('two requests not active together')
  cancelled.send('X 6');_,done=drain(cancelled)
  tokens,other=drain(survivor);check('active-cancel-isolation',done[2]=='cancel' and tokens==expected,other)
 for _ in range(100):
  s=status()
  if s[1:3]==[0,0]:break
  time.sleep(.01)
 check('all-slots-released',s[1:3]==[0,0],s)
 print('PASS concurrency edge cases',flush=True)
if __name__=='__main__':main()
