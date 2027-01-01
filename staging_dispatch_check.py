"""Zero-charge checks for grouped allowance priority and work-conserving provider permits."""
import asyncio, collections, os, time, threading
os.environ.update(YSW_ENV='staging',FIREBASE_PROJECT_ID='ysw-january-staging')
from staging_dispatch import allowance_dispatch,provider_dispatch
from provider_pool import ProviderPool

async def main():
    g=allowance_dispatch(4,2);started=[];events=collections.defaultdict(asyncio.Event)
    async def work(group,action,i):
        key=(group,action);await g.acquire(key,2)
        try:
            started.append(i)
            assert g.total<=4 and sum(v for (school,_),v in g.active.items() if school==group)<=2
            await events[i].wait()
        finally:g.release(key)
    tasks=[]
    async def add(group,action,i):
        t=asyncio.create_task(work(group,action,i));tasks.append(t);await asyncio.sleep(.002);return t
    await add('a','reserve','a1');await add('a','reserve','a2')
    await add('a','reserve','a3');await add('a','commit','ac');await add('b','reserve','b1');await add('b','reserve','b2')
    assert started==['a1','a2','b1','b2'],started
    events['a1'].set();await asyncio.sleep(.01);assert 'ac' in started and 'a3' not in started
    for k in ['a1','a2','a3','ac','b1','b2']:events[k].set()
    await asyncio.gather(*tasks);assert g.total==0 and not g.pending
    for _ in range(2):await g.acquire(('a','reserve'),.1)
    waiting=asyncio.create_task(g.acquire(('a','reserve'),.1));await asyncio.sleep(.01);waiting.cancel()
    try:await waiting
    except asyncio.CancelledError:pass
    try:await g.acquire(('a','reserve'),.01);raise AssertionError('timeout expected')
    except asyncio.TimeoutError:pass
    for _ in range(2):g.release(('a','reserve'))
    assert g.total==0 and not g.pending
    print('School caps, cross-school dispatch, commit priority, cancellation/timeout recovery: PASS')
    # All provider slots usable by comprehension when no story is queued.
    p=provider_dispatch(4,1)
    for _ in range(4):await p.acquire('comprehension',.05)
    story=asyncio.create_task(p.acquire('read_bundle',1))
    question=asyncio.create_task(p.acquire('comprehension',1))
    await asyncio.sleep(.01);p.release('comprehension');await asyncio.sleep(.01)
    assert story.done() and not question.done()
    p.release('read_bundle');await question
    for _ in range(4):p.release('comprehension')
    assert p.total==0
    pool=ProviderPool(workers=2,comprehension_limit=1,adaptive=True,queue_timeout=.08,work_timeout=1)
    entered=threading.Event();hold=threading.Event()
    def blocking():entered.set();hold.wait(.5)
    t=asyncio.create_task(pool.call(blocking,_stage='read_bundle'));await asyncio.to_thread(entered.wait,.2)
    t.cancel()
    try:await t
    except asyncio.CancelledError:pass
    assert pool.dispatch.total==1
    assert await pool.call(lambda:'ok',_stage='comprehension')=='ok'
    hold.set();await asyncio.sleep(.02);assert pool.dispatch.total==0
    pool.executor.shutdown(wait=True)
    print('Adaptive provider: idle capacity shared, story priority, cancellation retains live-worker permit: PASS')
    # 250 pupils, 11 fictional schools, reserve and commit exact once.
    g=allowance_dispatch(20,3);reserved=collections.Counter();committed=collections.Counter();peak=0
    async def pupil(i):
        nonlocal peak
        school=i//25
        for action,counter in [('reserve',reserved),('commit',committed)]:
            k=(school,action);await g.acquire(k,5)
            try:
                peak=max(peak,g.total)
                assert sum(v for (s,_),v in g.active.items() if s==school)<=3
                await asyncio.sleep(.003);counter[i]+=1
            finally:g.release(k)
            await asyncio.sleep(.002)
    await asyncio.gather(*(pupil(i) for i in range(250)))
    assert len(reserved)==len(committed)==250 and all(v==1 for v in [*reserved.values(),*committed.values()]) and g.total==0
    print('250 school-grouped synthetic pupils: 250 exact reserve + commit pairs; peak',peak)
if __name__=='__main__':asyncio.run(main())
