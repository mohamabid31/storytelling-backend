"""Bounded, projected dashboard reads. No credentials, saved stories or recordings returned."""
import asyncio,re,time
from datetime import date,datetime,timezone,timedelta
from fastapi import HTTPException,Request,Query
from fastapi.responses import JSONResponse
from provider_pool import ProviderPool
from request_security import security,KeyedLocks

FIELDS=('firstName','lastName','className','schoolId','orgId','storiesRead','storiesGenerated','totalReadingTime','genresExplored','favoriteGenres','readingActivity','activityLog','lastRead')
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

def event_date(x):
    value=x.get('date') or x.get('ts') or x.get('time')
    if hasattr(value,'isoformat'):return value.isoformat()
    if isinstance(value,dict):value=value.get('_seconds',value.get('seconds'))
    if isinstance(value,(int,float)):
        try:return datetime.fromtimestamp(value/1000 if value>1e12 else value,timezone.utc).isoformat()
        except (ValueError,OverflowError,OSError):return ''
    return str(value or '')

def compact(s,start,end,detail=False,metrics=False):
    d=s.to_dict() or {};out={k:d[k] for k in SAFE if k in d};out['id']=s.id
    activity=[x for x in (d.get('readingActivity') or d.get('activityLog') or []) if isinstance(x,dict)]
    out['lastRead']=event_date({'date':d.get('lastRead')}) or max((event_date(x) for x in activity),default='')
    out['periodUsed']=sum(float(x.get('storiesGenerated',0) or 0) for x in activity if start<=event_date(x)[:10]<end)
    if detail:out['readingActivity']=[{'date':event_date(x),**{k:x[k] for k in ('storiesGenerated','timeSpent') if k in x}} for x in activity]
    if metrics:
        weeks=set()
        for x in activity:
            try:
                day=date.fromisoformat(event_date(x)[:10]);weeks.add((day-timedelta(days=(day.weekday()+1)%7)).isoformat())
            except ValueError:pass
        out['readingActivity']=[{'date':x} for x in sorted(weeks)]
    return out

def roster(p,school,cursor,start,end,history=False,metrics=False):
    school,classes=scope(p,school)
    key=(p.uid,school,cursor,start,end,tuple(sorted(classes or [])),history,metrics)
    with locks.hold(key):
        now=time.monotonic();hit=cache.get(key)
        if hit and hit[0]>now:return hit[1]
        q=security.identity.db.collection('students').where('schoolId','==',school)
        if classes is not None and len(classes)==1:q=q.where('className','==',next(iter(classes)))
        q=q.select(FIELDS).order_by('__name__').limit(251)
        if cursor:q=q.start_after({'__name__':security.identity.db.collection('students').document(cursor)})
        rows=[];last_id=None;more=False
        # Consume the query stream one document at a time. Do not retain a page
        # of full history-bearing snapshots just to return compact summaries.
        for index,snap in enumerate(q.stream(timeout=15)):
            if index==250:more=True;break
            last_id=snap.id
            if classes is None or (snap.to_dict() or {}).get('className') in classes:
                rows.append(compact(snap,start,end,history,metrics))
        result={'students':rows,'nextCursor':last_id if more else None,'asOfUnix':int(time.time())}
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
    async def page(request:Request,school:str=Query('',max_length=128),cursor:str=Query('',pattern=r'^[A-Za-z0-9_-]{0,128}$'),start:str=Query(...),end:str=Query(...),history:bool=False,metrics:bool=False):
        try:
            a=date.fromisoformat(start);b=date.fromisoformat(end)
            if not 0<(b-a).days<=366:raise ValueError()
        except ValueError:raise HTTPException(422,'Choose a valid dashboard date range.')
        p,_=await security.principal(request)
        result=await pool.call(roster,p,school,cursor,start,end,history,metrics)
        return JSONResponse(result,headers={'Cache-Control':'private, no-store'})
    @app.get('/school-dashboard/pupil/{uid}')
    async def pupil(request:Request,uid:str,school:str=Query('',max_length=128)):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',uid):raise HTTPException(422,'Choose a valid pupil.')
        p,_=await security.principal(request)
        result=await pool.call(detail,p,school,uid)
        return JSONResponse(result,headers={'Cache-Control':'private, no-store'})
