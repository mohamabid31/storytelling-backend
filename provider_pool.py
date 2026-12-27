"""Bounded blocking I/O without holding the ASGI event loop or losing slots on cancellation."""
import asyncio
import functools
import os
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException

class ProviderPool:
    def __init__(self, workers=8, waiters=512, queue_timeout=15, work_timeout=50):
        self.executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='ysw-provider')
        self.slots=asyncio.Semaphore(workers)
        self.waiters=0;self.max_waiters=waiters
        self.queue_timeout=queue_timeout;self.work_timeout=work_timeout
    async def call(self,fn,*args,**kwargs):
        if self.waiters>=self.max_waiters:
            raise HTTPException(503,'The service is busy. Please try again shortly.',headers={'Retry-After':'5'})
        self.waiters+=1
        try:
            try: await asyncio.wait_for(self.slots.acquire(),self.queue_timeout)
            except asyncio.TimeoutError: raise HTTPException(503,'The service is busy. Please try again shortly.',headers={'Retry-After':'5'})
        finally:self.waiters-=1
        loop=asyncio.get_running_loop()
        try: future=self.executor.submit(functools.partial(fn,*args,**kwargs))
        except BaseException:
            self.slots.release();raise
        # A cancelled/timed-out HTTP request must not free a still-running provider slot.
        future.add_done_callback(lambda _:loop.call_soon_threadsafe(self.slots.release) if not loop.is_closed() else None)
        wrapped=asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f:None if f.cancelled() else f.exception())
        try:return await asyncio.wait_for(asyncio.shield(wrapped),self.work_timeout)
        except asyncio.TimeoutError:raise HTTPException(504,'The provider took too long. Please try again later.')

providers=ProviderPool(workers=int(os.getenv('YSW_PROVIDER_CONCURRENCY','8')))

def chat_create_sync(**kwargs):
    import openai
    kwargs['max_tokens']=min(10000,int(kwargs.get('max_tokens',5000)))
    try:return openai.ChatCompletion.create(**{**kwargs,'request_timeout':(3,30)})
    except openai.error.RateLimitError:raise HTTPException(503,'The story service is busy. Please try again shortly.',headers={'Retry-After':'5'})
    except openai.error.Timeout:raise HTTPException(504,'The story service took too long. Please try again later.')

# Stay below Fish's published five-request entry-tier limit without upgrading the account.
narration_providers=ProviderPool(workers=4,work_timeout=65)
