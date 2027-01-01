"""Local/hosted synthetic capacity comparison, no provider or Firebase calls.

Simulated I/O delays are inspired by prior real traces, not a live latency forecast.
Use actual middleware, provider semaphore, and HTTP routes; all identity/ledger/
allowance operations in memory. No secret or provider network access is needed.
"""
import asyncio, collections, json, math, os, time, threading
import httpx
from fastapi import FastAPI, HTTPException
from staging_capacity_mock_check import Ledger, Quota, RequestSecurity, Principal, ProviderPool, GenerationAdmission
SCALE=float(os.getenv('YSW_PROFILE_TIME_SCALE','.10'))
assert .02 <= SCALE <= .5

def summary(xs):
    a=sorted(xs);return {k:round(a[math.ceil(len(a)*p)-1],3) for k,p in [('p50',.5),('p95',.95),('max',1)]}

def delay(idx,median,spread):
    # Deterministic, bounded spread. Same latency workload for all configs.
    return median*(1+spread*((idx*73%101)-50)/50)*SCALE

class TimedLedger(Ledger):
    def __init__(self,fast):super().__init__();self.fast=fast
    def start(self,p,key,fingerprint,*args):
        # Model the new single atomic create with the measured single-write
        # latency; baseline models the observed former transactional claim.
        time.sleep(delay(int(p.uid),.54 if self.fast else 1.38,.45))
        owner,receipt=super().start(p,key,fingerprint,*args)
        if owner and self.fast:
            self.data[p.uid,key]['state']='debit_started';receipt={'state':'debit_started'}
        return owner,receipt
    def update(self,p,key,**kw):
        time.sleep(delay(int(p.uid),.54,.5));return super().update(p,key,**kw)
    def finish_generation(self,p,key,payload):
        time.sleep(delay(int(p.uid),1.2,.6));return super().finish_generation(p,key,payload)

class TimedQuota(Quota):
    def __init__(self,n):
        super().__init__();self.sem=asyncio.Semaphore(n)
    async def consume(self,p,token,key):
        async with self.sem:
            await asyncio.sleep(delay(int(p.uid),.917,.6));await super().consume(p,token,key)
    async def finish(self,p,token,key,action):
        async with self.sem:
            await asyncio.sleep(delay(int(p.uid),.765,.5));await super().finish(p,token,key,action)

async def run(active,workers,allowances,question_limit):
    sec=RequestSecurity();sec.generation_limit=sec.generation_active_limit=active
    sec.generation_slots=asyncio.Semaphore(active);sec.admission=GenerationAdmission(active,256,85)
    fast=question_limit is not None
    if not fast:
        sec.ledger_executor.shutdown(wait=True);sec.ledger_executor=None
    sec._ledger=TimedLedger(fast);sec.quota=TimedQuota(allowances)
    pool=ProviderPool(workers=workers,queue_timeout=40,work_timeout=50,comprehension_limit=question_limit)
    app=FastAPI();app.middleware('http')(sec.handle);counters=collections.Counter();peak=collections.Counter();lock=threading.Lock()
    async def principal(req):
        uid=req.headers['authorization'].split()[1]
        async with sec.auth_slots:await asyncio.sleep(delay(int(uid),.83,.6))
        return Principal(uid,'student','fictional-school',{}),uid
    sec.principal=principal
    def work(label,i,median):
        with lock:
            counters[label]+=1;counters['running_'+label]+=1
            peak[label]=max(peak[label],counters['running_'+label])
        try:time.sleep(delay(i,median,.55))
        finally:
            with lock:counters['running_'+label]-=1
    from fastapi import Request
    @app.post('/generate')
    async def generate(request:Request):
        i=int(request.state.principal.uid);await pool.call(work,'story',i,7.616,_stage='read_bundle')
        return {'story':f'Synthetic fictional story {i}','vocabulary':[{'word':'sample'}]}
    @app.post('/generate_questions')
    async def questions(request:Request):
        i=int(request.state.principal.uid);await pool.call(work,'questions',i,2.734,_stage='comprehension')
        return {'comprehensionQuestions':['Synthetic question']*5}
    @app.post('/mark_constructed_answer')
    async def marking():return {'score':3,'maxScore':3}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://isolated-test',timeout=100) as client:
        async def one(i):
            h={'Authorization':f'Bearer {i}','Idempotency-Key':f'profile-test-{i}'}
            started=time.monotonic()
            r=await client.post('/generate',json={'genre':'adventure'},headers=h);story=time.monotonic()-started
            assert r.status_code==200,(i,r.status_code,r.text)
            h['X-Story-Generation']=r.json()['generationId']
            q=await client.post('/generate_questions',json={'story':r.json()['story'],'numQuestions':5},headers=h)
            assert q.status_code==200 and len(q.json()['comprehensionQuestions'])==5,(i,q.status_code,q.text)
            m=await client.post('/mark_constructed_answer',json={'answer':'fake'},headers=h)
            assert m.status_code==200 and m.json()['score']==3,(i,m.status_code,m.text)
            return story,time.monotonic()-started
        rows=await asyncio.gather(*(one(i) for i in range(250)))
    assert counters['story']==counters['questions']==250
    assert len(sec.quota.reserves)==len(sec.quota.commits)==250 and not sec.quota.releases
    assert all(v==1 for v in sec.quota.reserves.values()) and all(v==1 for v in sec.quota.commits.values())
    assert sec.active==sec.generation_active==sec.admission.waiters==pool.waiters==0
    if question_limit:assert peak['questions']<=question_limit
    pool.executor.shutdown(wait=True)
    if sec.ledger_executor is not None:sec.ledger_executor.shutdown(wait=True)
    return dict(active=active,workers=workers,allowance=allowances,question_limit=question_limit,completed=250,exact_debits=250,story_elapsed_seconds=summary([r[0] for r in rows]),all_elapsed_seconds=summary([r[1] for r in rows]),peak=dict(peak),delay_scale=SCALE)

async def permit_check():
    pool=ProviderPool(workers=2,comprehension_limit=1,queue_timeout=.12,work_timeout=1)
    blocked=threading.Event();entered=threading.Event()
    def hold():
        entered.set();blocked.wait(.5)
    first=asyncio.create_task(pool.call(hold,_stage='comprehension'));await asyncio.to_thread(entered.wait,.2)
    second=asyncio.create_task(pool.call(lambda:'unexpected',_stage='comprehension'))
    await asyncio.sleep(.01)
    assert await pool.call(lambda:'story',_stage='read_bundle')=='story'
    second.cancel()
    try:await second
    except asyncio.CancelledError:pass
    third=asyncio.create_task(pool.call(lambda:'unexpected',_stage='comprehension'))
    try:await third;raise AssertionError('expected timeout')
    except HTTPException as e:assert e.status_code==503
    first.cancel()
    try:await first
    except asyncio.CancelledError:pass
    blocked.set();await asyncio.sleep(.02)
    assert await pool.call(lambda:'recovered',_stage='comprehension')=='recovered'
    pool.executor.shutdown(wait=True)
    print('Priority cap, queue cancellation and worker-permit recovery: PASS',flush=True)

async def main():
    await permit_check()
    for cfg in [(64,48,16,None),(80,56,20,14),(96,64,24,16)]:
        print('PROFILE',json.dumps(await run(*cfg)),flush=True)

if __name__=='__main__':asyncio.run(main())
