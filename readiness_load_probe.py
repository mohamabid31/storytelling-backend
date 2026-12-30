"""Temporary staging-only public-entry-point probe; never include in production."""
import os,asyncio,time,secrets,math
import httpx
from fastapi import Request,HTTPException
from request_security import security

def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!='ysw-january-staging':raise RuntimeError('Isolated staging only')
 jobs={};active=False;queue=asyncio.Queue(maxsize=1);worker_task=None
 async def admin(request):
  p,_=await security.principal(request)
  if p.role!='admin':raise HTTPException(403,'Assessment administrator required.')
 async def run(key,tokens,wait):
  nonlocal active
  rows=[];tag=secrets.token_hex(6)
  async with httpx.AsyncClient(timeout=120,trust_env=False,http2=False,limits=httpx.Limits(max_connections=300,max_keepalive_connections=300)) as c:
   async def one(i,token):
    t=time.monotonic();request_id=f'probe-{tag}-{i}';h={'Authorization':'Bearer '+token,'Idempotency-Key':request_id};x={'index':i,'complete':False,'busy':False,'retries':0,'statuses':[]}
    try:
     deadline=t+180
     while True:
      r=await c.post('https://ysw-january-readiness.onrender.com/generate',headers=h,json={'genre':'Adventure','length':'Short','ageGroup':'6-9 years old','storyDescription':'Synthetic public-entry readiness probe'})
      if not wait or r.status_code!=503 or not r.headers.get('Retry-After') or 'busy' not in r.json().get('detail','').lower() or time.monotonic()>deadline:break
      x['retries']+=1;await asyncio.sleep(5+secrets.randbelow(1500)/1000)
     x['statuses'].append(r.status_code);x['story_ms']=round(1000*(time.monotonic()-t),1)
     if r.status_code!=200:x['busy']=r.status_code==503;return
     d=r.json();story=d['story'];h['X-Story-Generation']=d['generationId']
     for path,body in [('/generate_questions',{'story':story}),('/mark_constructed_answer',{'answer':'The child found a map.','answerGuidance':{'keyPoints':['map']}}),('/tts',{'text':story})]:
      q=await c.post('https://ysw-january-readiness.onrender.com'+path,headers=h,json=body);x['statuses'].append(q.status_code)
     x['complete']=all(v==200 for v in x['statuses'])
    except Exception as e:x['transport_error']=type(e).__name__;x['transport_detail']=str(e)[:100]
    finally:x['total_ms']=round(1000*(time.monotonic()-t),1);rows.append(x)
   try:await asyncio.gather(*(one(i,t) for i,t in enumerate(tokens)))
   finally:
    def p95(vals):return sorted(vals)[max(0,math.ceil(.95*len(vals))-1)] if vals else None
    jobs[key]={'state':'done','count':len(tokens),'wait_for_busy':wait,'complete':sum(x['complete'] for x in rows),'busy':sum(x['busy'] for x in rows),'transport_errors':sum('transport_error'in x for x in rows),'story_p95_ms':p95([x['story_ms'] for x in rows if x['complete']]),'four_step_p95_ms':p95([x['total_ms'] for x in rows if x['complete']]),'outcomes':rows,'scope':'250 independent HTTP/1.1 public HTTPS connections from same hosted staging machine, no workspace egress proxy. Generator overhead is colocated; timings are not remote browser WAN measurements. All Firebase authentication/allowance/receipt entry points used; AI mocked.'};active=False
 async def worker():
  while True:
   key,tokens,wait=await queue.get()
   try:await run(key,tokens,wait)
   finally:queue.task_done()
 @app.on_event('startup')
 async def begin_worker():
  nonlocal worker_task
  worker_task=asyncio.create_task(worker())
 @app.on_event('shutdown')
 async def end_worker():
  if worker_task:worker_task.cancel()
 @app.post('/_readiness/load')
 async def start(request:Request):
  nonlocal active
  await admin(request)
  if active:raise HTTPException(409,'An assessment is already running.')
  raw=await request.body()
  if len(raw)>1000000:raise HTTPException(413,'Assessment request too large.')
  import json
  body=json.loads(raw);tokens=body.get('tokens',[])
  if not isinstance(tokens,list) or not 1<=len(tokens)<=250 or any(not isinstance(t,str) or len(t)>8192 for t in tokens):raise HTTPException(422,'Invalid synthetic pupil tokens.')
  active=True;key=secrets.token_urlsafe(24);jobs[key]={'state':'running'};queue.put_nowait((key,tokens,bool(body.get('wait',False))))
  return {'job':key}
 @app.get('/_readiness/load/{key}')
 async def result(key:str,request:Request):
  await admin(request)
  if key not in jobs:raise HTTPException(404,'Assessment not found.')
  return jobs[key]
