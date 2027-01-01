"""Targeted isolated capacity tests, no external providers/auth/storage."""
import asyncio, collections, os, sys, time, types, threading
from unittest.mock import patch
os.environ.update(YSW_ENV='staging', FIREBASE_PROJECT_ID='ysw-january-staging')
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
from request_security import RequestSecurity, Principal, GenerationAdmission
from provider_pool import ProviderPool, providers

class StoryRequest(BaseModel):
    genre:str='adventure'
class QuestionRequest(BaseModel):
    story:str
    questionMode:str='multiple_choice'
    numQuestions:int=3
    ageGroup:str='6-9 years old'
    readingLevel:str='auto'
fake_main=types.ModuleType('main');fake_main.StoryRequest=StoryRequest;fake_main.QuestionRequest=QuestionRequest
sys.modules['main']=fake_main

class Ledger:
    def __init__(self):
        self.data={};self.lock=threading.Lock();self.claims=collections.Counter()
    def start(self,p,key,fingerprint,*args):
        with self.lock:
            k=(p.uid,key)
            if k in self.data:return False,self.data[k].copy()
            self.claims[k]+=1; self.data[k]={'state':'started'}
            return True,{}
    def update(self,p,key,**kw):
        with self.lock:self.data[(p.uid,key)].update(kw)
    def finish_generation(self,p,key,payload):
        self.update(p,key,state='ready',result=payload)
    def context(self,p,key):
        with self.lock:
            row=self.data.get((p.uid,key))
            if not row or row.get('state')!='ready':raise HTTPException(403,'Open your own story')
            return row.copy()
    def unlock(self,p,key):pass
class Quota:
    def __init__(self):
        self.reserves=collections.Counter();self.commits=collections.Counter();self.releases=collections.Counter()
    async def consume(self,p,token,key):self.reserves[p.uid,key]+=1
    async def finish(self,p,token,key,action):
        (self.commits if action=='commit' else self.releases)[p.uid,key]+=1

async def main():
    sec=RequestSecurity()
    assert sec.generation_limit==96 and sec.generation_active_limit==96
    assert providers.executor._max_workers==64
    sec._ledger=Ledger();sec.quota=Quota()
    pool=ProviderPool(workers=64,queue_timeout=3,work_timeout=3,comprehension_limit=16)
    counts=collections.Counter(); peak=[0,0]; running=0; workers_lock=threading.Lock()
    def fake_work(label):
        nonlocal running
        with workers_lock:
            counts[label]+=1;running+=1;peak[1]=max(peak[1],running)
        try:time.sleep(.012);return label
        finally:
            with workers_lock:running-=1
    async def principal(req):
        uid=req.headers['authorization'].split()[1]
        peak[0]=max(peak[0],sec.generation_active)
        return Principal(uid,'student','synthetic-school',{}),uid
    sec.principal=principal
    app=FastAPI();app.middleware('http')(sec.handle)
    @app.post('/generate')
    async def generate():
        await pool.call(fake_work,'story',_stage='story')
        return {'story':'Synthetic story\n\n[Word Count: 2]','vocabulary':[{'word':'sample'}],'readingSettings':{'ageGroup':'6-9 years old','readingLevel':'auto'},'_stagingPreparedQuestions':{'mode':'multiple_choice','comprehensionQuestions':['One','Two','Three'],'correctAnswers':['A','B','C']}}
    @app.post('/generate_questions')
    async def question_fallback():
        return {'legacy':True}
    @app.post('/moderate')
    async def moderate():return {'flagged':False}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://isolated-test',timeout=10) as client:
        def headers(i):return {'Authorization':f'Bearer pupil-{i}','Idempotency-Key':f'fictional-capacity-{i}'}
        async def one(i):return await client.post('/generate',json={'genre':'adventure'},headers=headers(i))
        started=time.monotonic()
        tasks=[asyncio.create_task(one(i)) for i in range(250)]
        await asyncio.sleep(.02)
        # Non-generation remains serviceable while generation is saturated.
        other=await client.post('/moderate',headers={'Authorization':'Bearer teacher'},json={})
        assert other.status_code==200
        invalid=await client.post('/generate',json={})
        assert invalid.status_code==401
        results=await asyncio.gather(*tasks)
        assert all(r.status_code==200 for r in results),collections.Counter(r.status_code for r in results)
        assert len({r.json()['generationId'] for r in results})==250
        assert all('_stagingPreparedQuestions' not in r.json() for r in results)
        owner_headers={**headers(0),'X-Story-Generation':results[0].json()['generationId']}
        cached=await client.post('/generate_questions',json={'story':'Synthetic story'},headers=owner_headers)
        assert cached.status_code==200 and len(cached.json()['comprehensionQuestions'])==3
        custom=await client.post('/generate_questions',json={'story':'Synthetic story','numQuestions':4},headers=owner_headers)
        assert custom.status_code==200 and custom.json()=={'legacy':True}
        other_owner={**headers(1),'X-Story-Generation':results[0].json()['generationId']}
        forbidden=await client.post('/generate_questions',json={'story':'Synthetic story'},headers=other_owner)
        assert forbidden.status_code==403
        print('Prepared questions: owner-only, hidden from generation, exact matching request; custom mode retains legacy route')
        assert sum(sec.quota.reserves.values())==sum(sec.quota.commits.values())==250
        assert len(sec.quota.reserves)==len(sec.quota.commits)==250 and not sec.quota.releases
        assert all(v==1 for v in sec.quota.reserves.values()) and all(v==1 for v in sec.quota.commits.values())
        assert len(sec.ledger.claims)==250 and all(v==1 for v in sec.ledger.claims.values())
        assert counts=={'story':250}
        assert sec.active==sec.generation_active==sec.admission.waiters==0
        print('250 mock admissions: 250/250 success, 250 exact reserves/commits, 250 fake provider calls, seconds',round(time.monotonic()-started,3),'peak active/workers',peak)
        # Concurrent duplicate and completed replay: same stable ID and one charge.
        duplicates=await asyncio.gather(*(one(999) for _ in range(8)))
        assert all(r.status_code==200 for r in duplicates)
        assert sec.quota.reserves[('pupil-999','fictional-capacity-999')]==1
        assert sec.quota.commits[('pupil-999','fictional-capacity-999')]==1
        assert (await one(999)).status_code==200
        assert counts=={'story':251}
        print('duplicate/replay: one provider journey, one debit')
        old=sec.admission
        sec.admission=GenerationAdmission(1,1,.02)
        await sec.admission.acquire()
        rejected=await one(1000)
        assert rejected.status_code==503 and rejected.headers['X-YSW-Busy-Reason']=='admission_queue_timeout'
        assert ('pupil-1000','fictional-capacity-1000') not in sec.ledger.claims
        assert ('pupil-1000','fictional-capacity-1000') not in sec.quota.reserves
        sec.admission.release();sec.admission=old
        print('admission rejection: no receipt, no debit, no provider call')
    # Explicit queue-full, timeout and cancellation checks, isolated from provider work.
    g=GenerationAdmission(1,1,.05);await g.acquire()
    queued=asyncio.create_task(g.acquire());await asyncio.sleep(.005)
    try:await g.acquire();raise AssertionError('expected full')
    except HTTPException as e:assert e.status_code==503 and e.headers['X-YSW-Busy-Reason']=='admission_queue_full'
    try:await queued;raise AssertionError('expected timeout')
    except HTTPException as e:assert e.status_code==503 and e.headers['X-YSW-Busy-Reason']=='admission_queue_timeout'
    assert g.waiters==0
    cancelled=asyncio.create_task(g.acquire());await asyncio.sleep(.005);cancelled.cancel()
    try:await cancelled
    except asyncio.CancelledError:pass
    assert g.waiters==0
    g.release();await g.acquire();g.release()
    print('queue full / timeout / cancellation: bounded and released correctly')
    pool.executor.shutdown(wait=True)
    # Worker permit must not leak or be released while a cancelled worker is still running.
    blocked=threading.Event();entered=threading.Event()
    one_worker=ProviderPool(workers=1,queue_timeout=.02,work_timeout=1)
    def hold():
        entered.set();blocked.wait(1);return 'done'
    first=asyncio.create_task(one_worker.call(hold))
    await asyncio.to_thread(entered.wait,.5)
    first.cancel()
    try:await first
    except asyncio.CancelledError:pass
    try:await one_worker.call(lambda:'unexpected');raise AssertionError('worker released early')
    except HTTPException as e:assert e.status_code==503
    blocked.set()
    await asyncio.sleep(.03)
    assert await one_worker.call(lambda:'recovered')=='recovered'
    one_worker.executor.shutdown(wait=True)
    print('cancelled provider worker retains permit until true completion')

if __name__=='__main__':asyncio.run(main())
