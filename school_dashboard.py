"""Bounded, projected dashboard reads. No credentials, saved stories or recordings returned."""
import asyncio,re,time
from datetime import date
from fastapi import HTTPException,Request,Query
from fastapi.responses import JSONResponse
from provider_pool import ProviderPool
from request_security import security,KeyedLocks

FIELDS=('firstName','lastName','className','schoolId','orgId','storiesRead','storiesGenerated','totalReadingTime','genresExplored','favoriteGenres','readingActivity')
SAFE=('firstName','lastName','className','storiesRead','storiesGenerated','totalReadingTime','genresExplored','favoriteGenres')
cache={};locks=KeyedLocks();pool=ProviderPool(workers=2,waiters=16,queue_timeout=5,work_timeout=20)

def scope(p,school):
    school=school or p.school_id
    if not school or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',school):raise HTTPException(422,'Choose a valid school.')
    if p.role not in {'admin','school_admin','teacher'} or (p.role!='admin' and p.school_id!=school):raise HTTPException(403,'This school is not available to your account.')
    classes=None
    if p.role=='teacher':
        t=security.identity.db.collection('teachers').document(p.uid).get(field_paths=['schoolId','orgId','className','classes']).to_dict() or {}
        if (t.get('schoolId') or t.get('orgId'))!=school:raise HTTPException(403,'School membership changed. Please sign in again.')
        classes={x for x in [t.get('className'),*t.get('classes',[])] if isinstance(x,str) and x}
        if not classes:raise HTTPException(403,'Your account has no assigned class.')
    return school,classes

def compact(s,start,end,detail=False):
    d=s.to_dict() or {};out={k:d[k] for k in SAFE if k in d};out['id']=s.id
    activity=[x for x in d.get('readingActivity',[]) if isinstance(x,dict)]
    out['periodUsed']=sum(float(x.get('storiesGenerated',0) or 0) for x in activity if start<=str(x.get('date',''))[:10]<end)
    if detail:out['readingActivity']=[{k:x[k] for k in ('date','storiesGenerated','timeSpent') if k in x} for x in activity]
    return out

def roster(p,school,cursor,start,end):
    school,classes=scope(p,school)
    key=(p.uid,school,cursor,start,end,tuple(sorted(classes or [])))
    with locks.hold(key):
        now=time.monotonic();hit=cache.get(key)
        if hit and hit[0]>now:return hit[1]
        from google.cloud.firestore_v1 import FieldPath
        q=security.identity.db.collection('students').where('schoolId','==',school).select(FIELDS).order_by('__name__').limit(101)
        if cursor:q=q.start_after({'__name__':security.identity.db.collection('students').document(cursor)})
        snaps=list(q.stream(timeout=15));page=snaps[:100]
        result={'students':[compact(s,start,end) for s in page if classes is None or (s.to_dict() or {}).get('className') in classes], 'nextCursor':page[-1].id if len(snaps)>100 else None,'asOfUnix':int(time.time())}
        if len(cache)>=128:
            for k in list(cache):
                if cache[k][0]<=now:cache.pop(k,None)
            if len(cache)>=128:cache.pop(next(iter(cache)))
        cache[key]=(now+25,result)
        return result

def detail(p,school,uid):
    school,classes=scope(p,school)
    snap=security.identity.db.collection('students').document(uid).get(field_paths=FIELDS)
    d=snap.to_dict() or {}
    if not snap.exists or (d.get('schoolId') or d.get('orgId'))!=school or (classes is not None and d.get('className') not in classes):raise HTTPException(404,'This pupil is not available to your account.')
    return compact(snap,'0001-01-01','9999-12-31',True)

def install(app):
    @app.get('/school-dashboard/roster')
    async def page(request:Request,school:str=Query('',max_length=128),cursor:str=Query('',pattern=r'^[A-Za-z0-9_-]{0,128}$'),start:str=Query(...),end:str=Query(...)):
        try:
            a=date.fromisoformat(start);b=date.fromisoformat(end)
            if not 0<(b-a).days<=366:raise ValueError()
        except ValueError:raise HTTPException(422,'Choose a valid dashboard date range.')
        p,_=await security.principal(request)
        result=await pool.call(roster,p,school,cursor,start,end)
        return JSONResponse(result,headers={'Cache-Control':'private, no-store'})
    @app.get('/school-dashboard/pupil/{uid}')
    async def pupil(request:Request,uid:str,school:str=Query('',max_length=128)):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',uid):raise HTTPException(422,'Choose a valid pupil.')
        p,_=await security.principal(request)
        result=await pool.call(detail,p,school,uid)
        return JSONResponse(result,headers={'Cache-Control':'private, no-store'})
