"""Single-event-loop, cancellation-safe bounded dispatch for isolated staging."""
import asyncio
from collections import Counter, deque

class Dispatch:
    def __init__(self, limit, eligible, priority):
        self.limit=limit;self.eligible=eligible;self.priority=priority
        self.active=Counter();self.total=0;self.pending=deque()

    def _pump(self):
        while self.total < self.limit:
            # Only grant eligible requests, retaining FIFO within each priority.
            candidates=[(i,row) for i,row in enumerate(self.pending) if not row[1].done() and self.eligible(row[0],self.active)]
            if not candidates:return
            i,(kind,future)=min(candidates,key=lambda p:(self.priority(p[1][0],self.active,self.pending),p[0]))
            del self.pending[i];self.active[kind]+=1;self.total+=1;future.set_result(True)

    async def acquire(self,kind,timeout):
        f=asyncio.get_running_loop().create_future();row=(kind,f)
        self.pending.append(row);self._pump()
        try:
            await asyncio.wait_for(asyncio.shield(f),timeout)
        except BaseException:
            if f.done() and not f.cancelled():self.release(kind)
            else:
                f.cancel()
                try:self.pending.remove(row)
                except ValueError:pass
                self._pump()
            raise

    def release(self,kind):
        if self.active[kind]<=0:raise RuntimeError('unbalanced dispatcher permit')
        self.active[kind]-=1;self.total-=1
        if not self.active[kind]:del self.active[kind]
        self._pump()

def allowance_dispatch(limit,school_limit):
    # Group by school, share the same cap across reserve/commit/release.
    def eligible(k,active):return sum(v for (school,_),v in active.items() if school==k[0])<school_limit
    return Dispatch(limit,eligible,lambda k,a,p:0 if k[1] in ('commit','release') else 1)

def provider_dispatch(limit,question_floor):
    # Work conserving: when no story is waiting, comprehension may use every
    # idle worker. When both types are waiting, ensure questions get their
    # floor, then favour first-story/recovery requests.
    return Dispatch(limit,lambda k,a:True,lambda k,a,p:0 if k=='comprehension' and a[k]<question_floor else (1 if k!='comprehension' else 2))
