"""Bounded blocking I/O without holding the ASGI event loop or losing slots on cancellation."""
import asyncio
import functools
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException
from staging_dispatch import provider_dispatch

STAGE_QUEUE = os.getenv('YSW_ENV') == 'staging' and os.getenv('FIREBASE_PROJECT_ID') == 'ysw-january-staging'
log = logging.getLogger(__name__)

def timing(label, stage, started, outcome='ok', waiters=0):
    if STAGE_QUEUE:
        log.info('ysw_capacity stage=%s provider=%s outcome=%s elapsed_ms=%d waiters=%d',
                 stage,label,outcome,round((time.monotonic()-started)*1000),waiters)

class ProviderPool:
    def __init__(self, workers=8, waiters=512, queue_timeout=15, work_timeout=50, comprehension_limit=None,adaptive=False):
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='ysw-provider')
        self.slots=asyncio.Semaphore(workers)
        # Reserve provider capacity for first story responses; comprehension
        # still has a guaranteed opportunity through the shared FIFO pool.
        self.comprehension_slots=asyncio.Semaphore(comprehension_limit) if comprehension_limit and not adaptive else None
        self.dispatch=provider_dispatch(workers,comprehension_limit or 16) if adaptive else None
        self.waiters=0;self.max_waiters=waiters
        self.queue_timeout=queue_timeout;self.work_timeout=work_timeout
    async def call(self,fn,*args,_stage=None,**kwargs):
        label=_stage or getattr(fn,'__name__','operation')
        started=time.monotonic()
        if self.waiters>=self.max_waiters:
            timing(label,'provider_slot',started,'queue_full',self.waiters)
            raise HTTPException(503,'The service is busy. Please try again shortly.',headers={'Retry-After':'5'})
        self.waiters+=1
        auxiliary=False; acquired=False
        try:
            async def acquire():
                nonlocal auxiliary,acquired
                if self.dispatch is not None:
                    await self.dispatch.acquire(label,self.queue_timeout);acquired=True;return
                if label=='comprehension' and self.comprehension_slots is not None:
                    await self.comprehension_slots.acquire();auxiliary=True
                await self.slots.acquire();acquired=True
            try: await asyncio.wait_for(acquire(),self.queue_timeout)
            except asyncio.TimeoutError:
                timing(label,'provider_slot',started,'queue_timeout',self.waiters)
                raise HTTPException(503,'The service is busy. Please try again shortly.',headers={'Retry-After':'5'})
        except BaseException:
            if acquired:
                if self.dispatch is not None:self.dispatch.release(label)
                else:self.slots.release()
            if auxiliary:self.comprehension_slots.release()
            raise
        finally:self.waiters-=1
        timing(label,'provider_slot',started,waiters=self.waiters)
        loop=asyncio.get_running_loop()
        work_started=time.monotonic()
        try: future=self.executor.submit(functools.partial(fn,*args,**kwargs))
        except BaseException:
            if self.dispatch is not None:self.dispatch.release(label)
            else:self.slots.release()
            if auxiliary:self.comprehension_slots.release()
            raise
        # A cancelled/timed-out HTTP request must not free a still-running provider slot.
        def release_permits():
            if self.dispatch is not None:self.dispatch.release(label)
            else:self.slots.release()
            if auxiliary:self.comprehension_slots.release()
        future.add_done_callback(lambda _:loop.call_soon_threadsafe(release_permits) if not loop.is_closed() else None)
        wrapped=asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f:None if f.cancelled() else f.exception())
        outcome='error'
        try:
            result=await asyncio.wait_for(asyncio.shield(wrapped),self.work_timeout)
            outcome='ok';return result
        except asyncio.TimeoutError:
            outcome='timeout';raise HTTPException(504,'The provider took too long. Please try again later.')
        finally:
            timing(label,'provider_work',work_started,outcome,self.waiters)

provider_workers=int(os.getenv('YSW_PROVIDER_CONCURRENCY','56' if STAGE_QUEUE else '8'))
if STAGE_QUEUE and not 8<=provider_workers<=64:raise RuntimeError('Staging provider worker limit must be between 8 and 64')
providers=ProviderPool(workers=provider_workers,queue_timeout=40 if STAGE_QUEUE else 15,
    comprehension_limit=min(16,max(1,provider_workers//4)) if STAGE_QUEUE else None,adaptive=STAGE_QUEUE)

def chat_create_sync(**kwargs):
    import openai
    kwargs['max_tokens']=min(10000,int(kwargs.get('max_tokens',5000)))
    try:return openai.ChatCompletion.create(**{**kwargs,'request_timeout':(3,30)})
    except openai.error.RateLimitError:raise HTTPException(503,'The story service is busy. Please try again shortly.',headers={'Retry-After':'5'})
    except openai.error.Timeout:raise HTTPException(504,'The story service took too long. Please try again later.')

# Stay below Fish's published five-request entry-tier limit without upgrading the account.
narration_providers=ProviderPool(workers=4,work_timeout=65)
