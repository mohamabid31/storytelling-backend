"""Authenticated request boundary, durable generation receipts and exactly-once statistics.

No entitlement schedule is duplicated here. The existing deployed allowance functions
remain authoritative. Deployment is fail-closed until their contract is reviewed.
"""
import asyncio
import hashlib
import json
import logging
import random
import os
import re
import threading
from contextlib import contextmanager
from functools import wraps, partial
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass
from datetime import datetime,timezone,timedelta
import httpx
from fastapi import HTTPException,Request
from staging_dispatch import allowance_dispatch
from fastapi.responses import JSONResponse,Response
from pydantic import BaseModel,Field

PROTECTED={'/generate','/generate_questions','/mark_constructed_answer','/tts','/tts_phonics','/generate_phonics','/generate_image','/moderate','/reading/complete','/recordings/read'}
PROJECT='yourstoryworld-df05d'
MAX_BODY=262144

# Deliberately confined to the already isolated January assessment service.
STAGE_QUEUE = os.getenv('YSW_ENV') == 'staging' and os.getenv('FIREBASE_PROJECT_ID') == 'ysw-january-staging'
log = logging.getLogger(__name__)

def stage_timing(stage, started, outcome='ok', **counts):
    if STAGE_QUEUE:
        log.info('ysw_capacity stage=%s outcome=%s elapsed_ms=%d %s', stage, outcome,
                 round((time.monotonic()-started)*1000),
                 ' '.join(f'{k}={v}' for k,v in counts.items()))

def stage_int(name, default, lower, upper):
    if not STAGE_QUEUE:return default
    value=int(os.getenv(name,str(default)))
    if not lower<=value<=upper:raise RuntimeError(f'{name} is outside its safe range')
    return value

class GenerationAdmission:
    """Bound waiting connections before auth/receipt; do not occupy active request slots."""
    def __init__(self, slots, max_waiters, wait_seconds):
        self.slots=asyncio.Semaphore(slots)
        self.waiters=0
        self.max_waiters=max_waiters
        self.wait_seconds=wait_seconds

    async def acquire(self):
        started=time.monotonic()
        if self.waiters>=self.max_waiters:
            stage_timing('admission',started,'queue_full',waiters=self.waiters)
            raise HTTPException(503,'Story creation is busy. Please try again shortly.',
                                headers={'Retry-After':str(random.randint(5,9)),'X-YSW-Busy-Reason':'admission_queue_full'})
        self.waiters+=1
        try:
            try:
                await asyncio.wait_for(self.slots.acquire(),self.wait_seconds)
            except asyncio.TimeoutError:
                stage_timing('admission',started,'queue_timeout',waiters=self.waiters)
                raise HTTPException(503,'Story creation is busy. Please try again shortly.',
                                    headers={'Retry-After':str(random.randint(5,9)),'X-YSW-Busy-Reason':'admission_queue_timeout'})
            stage_timing('admission',started,waiters=self.waiters)
        finally:
            self.waiters-=1

    def release(self):
        self.slots.release()

def now():return datetime.now(timezone.utc)
def digest(value):return hashlib.sha256(value.encode()).hexdigest()

def public_story(payload):
    return {k:v for k,v in payload.items() if k!="_stagingPreparedQuestions"} if STAGE_QUEUE else payload

def prepared_story_text(value):
    # The school frontend explicitly removes the word-count footer before asking
    # for questions. Strip only that known footer; do not accept edited story text.
    return re.sub(r'\n?\[Word Count:\s*\d+\]\s*$','',str(value).replace('\r\n','\n'),flags=re.I).strip()

def clean_story(value):
    return re.sub(r'\n\s*(?:Word count|Total words)\s*[:=]?\s*[\d,]+(?:\s*words?)?\s*$','',str(value),flags=re.I).strip()

@dataclass
class Principal:
    uid:str
    role:str
    school_id:str
    data:dict

def firebase_environment():
    project=os.getenv('FIREBASE_PROJECT_ID',PROJECT)
    emulated=bool(os.getenv('FIRESTORE_EMULATOR_HOST') or os.getenv('FIREBASE_AUTH_EMULATOR_HOST'))
    staging=os.getenv('YSW_ENV')=='staging'
    if staging and (not os.getenv('FIREBASE_PROJECT_ID') or project==PROJECT or emulated):
        raise RuntimeError('Hosted staging requires an explicit separate Firebase project')
    bucket=os.getenv('FIREBASE_STORAGE_BUCKET',project+('.appspot.com' if emulated else '.firebasestorage.app'))
    if staging and (not os.getenv('FIREBASE_STORAGE_BUCKET') or bucket not in {project+'.appspot.com',project+'.firebasestorage.app'}):
        raise RuntimeError('Hosted staging requires its own explicit Storage bucket')
    return project,bucket,emulated

class FirebaseIdentity:
    def __init__(self):
        import firebase_admin
        from firebase_admin import auth,firestore
        self.project,bucket,emulated=firebase_environment()
        if emulated and not (self.project.startswith('demo-') and os.getenv('YSW_TEST_MODE')=='1'):
            raise RuntimeError('Firebase emulators require an explicit demo-only test configuration')
        try:self.app=firebase_admin.get_app()
        except ValueError:
            if emulated:
                from firebase_admin import credentials
                from google.auth.credentials import AnonymousCredentials
                class DemoCredential(credentials.Base):
                    def get_credential(self):return AnonymousCredentials()
                self.app=firebase_admin.initialize_app(DemoCredential(),options={'projectId':self.project,'storageBucket':bucket})
            else:self.app=firebase_admin.initialize_app(options={'projectId':self.project,'storageBucket':bucket})
        if self.app.project_id!=self.project:raise RuntimeError('Firebase Admin project does not match the configured environment')
        self.auth=auth;self.db=firestore.client(self.app);self.cache={};self.lock=threading.Lock()
    def resolve(self,token):
        key=digest(token)
        with self.lock:hit=self.cache.get(key)
        if hit and hit[0]>time.time():return hit[1]
        try:claims=self.auth.verify_id_token(token,app=self.app,check_revoked=True)
        except Exception:raise HTTPException(401,'Please sign in again.',headers={'WWW-Authenticate':'Bearer'})
        uid=claims.get('uid') or claims.get('sub')
        if not isinstance(uid,str) or not uid or len(uid)>128:raise HTTPException(401,'Please sign in again.')
        data=self.db.collection('users').document(uid).get(field_paths=['role','schoolId','orgId','entitlements','subscription','familyProfiles','testQuota']).to_dict()
        if not data:raise HTTPException(403,'Your account is not ready. Please contact support.')
        role=str(data.get('role') or 'free').lower()
        if role not in {'user','free','personal','family','family_lite','big_family','student','teacher','school_admin','admin'}:raise HTTPException(403,'This account is not authorised.')
        school_id=data.get('schoolId') or data.get('orgId') or ''
        if role in {'student','teacher','school_admin'}:
            if role!='school_admin':
                membership=self.db.collection('students' if role=='student' else 'teachers').document(uid).get(field_paths=['schoolId','orgId']).to_dict() or {}
                assigned=membership.get('schoolId') or membership.get('orgId')
                if not assigned or (school_id and assigned!=school_id):raise HTTPException(403,'School membership could not be verified.')
                school_id=assigned
            if not school_id:raise HTTPException(403,'School membership could not be verified.')
        data={**data,'familyProfiles':[{'name':x.get('name','')} for x in data.get('familyProfiles',[]) if isinstance(x,dict)]}
        principal=Principal(uid,role,school_id,data)
        # Cache only briefly; identity, revocation, disabled state and membership are rechecked.
        expires=min(float(claims.get('exp',0)),time.time()+15)
        with self.lock:
            if len(self.cache)>=1024:self.cache.clear()
            self.cache[key]=(expires,principal)
        return principal

class ExistingAllowances:
    def __init__(self,project=None):
        self.project=project or os.getenv('FIREBASE_PROJECT_ID',PROJECT)
        self._client=None
        self.slots=asyncio.Semaphore(8)
        self.dispatch=allowance_dispatch(stage_int("YSW_ALLOWANCE_CONCURRENCY",20,8,24),3) if STAGE_QUEUE else None
        self.base=os.getenv('YSW_ALLOWANCE_BASE_URL',f'https://us-central1-{self.project}.cloudfunctions.net').rstrip('/')
        if not self.base.startswith('https://us-central1-') and not (self.project.startswith('demo-') and os.getenv('YSW_TEST_MODE')=='1' and self.base.startswith('http://127.0.0.1:')):raise RuntimeError('Custom allowance URLs are restricted to explicit demo tests')
    async def close(self):
        if self._client is not None:await self._client.aclose();self._client=None
    async def consume(self,principal,token,request_id):return await self._call(principal,token,request_id,'reserve')
    async def finish(self,principal,token,request_id,action):return await self._call(principal,token,request_id,action)
    async def _call(self,principal,token,request_id,action):
        started=time.monotonic()
        key=(principal.school_id if principal.role=='student' else principal.uid,action)
        try:
            if self.dispatch is not None:await self.dispatch.acquire(key,30)
            else:await asyncio.wait_for(self.slots.acquire(),30)
        except asyncio.TimeoutError:
            stage_timing('allowance_slot',started,'timeout')
            raise HTTPException(503,'Allowance checks are busy. Please try again shortly.',headers={'Retry-After':'5'})
        stage_timing('allowance_slot',started)
        work_started=time.monotonic();outcome='error'
        try:
            result=await self._call_impl(principal,token,request_id,action)
            outcome='ok';return result
        finally:
            if self.dispatch is not None:self.dispatch.release(key)
            else:self.slots.release()
            stage_timing('allowance_'+action,work_started,outcome)
    async def _call_impl(self,principal,token,request_id,action):
        if os.getenv('YSW_ALLOWANCE_CONTRACT')!='reviewed-v1':raise HTTPException(503,'The allowance integration is awaiting verification.')
        if principal.role in {'teacher','school_admin','admin'}:return {'ok':True,'units':0}
        service_token=os.getenv('YSW_ALLOWANCE_BACKEND_TOKEN','')
        if len(service_token)<32:raise HTTPException(503,'The allowance service identity is not configured.')
        name='consumeStorySchool' if principal.role=='student' else 'consumeStoryHttp'
        payload={'units':1,'reason':'story_generate','requestId':request_id,'action':action}
        if principal.role=='student':payload={'data':{'orgId':principal.school_id,'studentId':principal.uid,'requestId':request_id,'action':action}}
        # The reviewed Functions implement idempotent receipts for all three
        # actions. Retry only their transport/5xx failures, never AI generation.
        for attempt in range(2):
            try:
                if self._client is None:self._client=httpx.AsyncClient(timeout=httpx.Timeout(20,connect=3),trust_env=False,limits=httpx.Limits(max_connections=32,max_keepalive_connections=24 if STAGE_QUEUE else 16,keepalive_expiry=30 if STAGE_QUEUE else 5))
                response=await self._client.post(f'{self.base}/{name}',headers={'Authorization':f'Bearer {token}','X-YSW-Backend-Key':service_token},json=payload)
                data=response.json();data=data.get('result',data)
                if response.status_code<500 or attempt==1:break
            except Exception:
                if attempt==1:raise HTTPException(503,'Allowance confirmation is unavailable. Keep the same request ID for recovery.')
            await asyncio.sleep(.2)

        if response.status_code in (401,403):raise HTTPException(response.status_code,'Your account could not be authorised.')
        if response.status_code in (402,429):raise HTTPException(429,'There are no story credits available for this period.')
        if response.status_code>=400 or data.get('ok') is not True:raise HTTPException(503,'Allowance confirmation is unavailable. Please contact support.')
        return data

class KeyedLocks:
    def __init__(self):self.guard=threading.Lock();self.entries={}
    @contextmanager
    def hold(self,key):
        with self.guard:
            entry=self.entries.setdefault(key,{'lock':threading.Lock(),'refs':0});entry['refs']+=1
        try:
            with entry['lock']:yield
        finally:
            with self.guard:
                entry['refs']-=1
                if not entry['refs']:self.entries.pop(key,None)

def serial_stats(fn):
    @wraps(fn)
    def wrapped(self,principal,*args,**kwargs):
        with self.stat_locks.hold(principal.uid):return fn(self,principal,*args,**kwargs)
    return wrapped

class FirestoreLedger:
    def __init__(self,db):self.db=db;self.stat_locks=KeyedLocks()
    def ref(self,uid,key):return self.db.collection('storyRequests').document(digest(uid+'\n'+key))
    def start(self,p,key,fingerprint,profile,mode,genre):
        from firebase_admin import firestore
        target=self.ref(p.uid,key)
        # An atomic create is a single network operation for a new request. It
        # cannot overwrite an existing receipt; retries/recovery still go
        # through the original transactional state machine.
        if STAGE_QUEUE:
            from google.api_core.exceptions import AlreadyExists
            fresh={'uid':p.uid,'schoolId':p.school_id,'fingerprint':fingerprint,'state':'debit_started','createdAt':now(),'expiresAt':now()+timedelta(days=7),'profile':profile,'mode':mode,'genre':genre,'readSeconds':0,'readCounted':False}
            try:
                target.create(fresh)
                return True,fresh
            except AlreadyExists:
                pass
        @firestore.transactional
        def claim(tx):
            existing=target.get(transaction=tx)
            if existing.exists:
                d=existing.to_dict()
                if d.get('fingerprint')!=fingerprint:raise HTTPException(409,'This request ID was already used for different story choices.')
                touched=d.get('updatedAt') or d.get('createdAt')
                stale=hasattr(touched,'timestamp') and now().timestamp()-touched.timestamp()>300
                if stale and d.get('state') in {'started','debit_started','generating'}:
                    if d['state']=='generating':
                        recovery={'state':'release_pending','generationErrorStatus':503,'updatedAt':now()}
                        tx.update(target,recovery)
                        return False,{**d,**recovery}
                    tx.update(target,{'state':'started','updatedAt':now()})
                    return True,{**d,'state':'started'}
                if d.get('state')=='reserve_uncertain':
                    # No provider was dispatched before this marker. Claim the
                    # recovery atomically, then reuse the same quota receipt.
                    tx.update(target,{'state':'started','updatedAt':now()})
                    return True,{**d,'state':'started'}
                return False,d
            data={'uid':p.uid,'schoolId':p.school_id,'fingerprint':fingerprint,'state':'started','createdAt':now(),'expiresAt':now()+timedelta(days=7),'profile':profile,'mode':mode,'genre':genre,'readSeconds':0,'readCounted':False}
            tx.create(target,data);return True,data
        return claim(self.db.transaction(max_attempts=20))
    def unlock(self,p,key):return None  # Each request has an atomic allowance receipt; independent family readers can run concurrently.
    def update(self,p,key,**fields):self.ref(p.uid,key).update({**fields,'updatedAt':now()})
    def context(self,p,key):
        data=self.ref(p.uid,key).get().to_dict()
        if not data or data.get('uid')!=p.uid or data.get('state')!='ready':raise HTTPException(403,'Open a story from your own account to use this activity.')
        return data
    @serial_stats
    def finish_generation(self,p,key,result):
        from firebase_admin import firestore
        target=self.ref(p.uid,key)
        user_ref=self.db.collection('users').document(p.uid)
        stats_ref=self.db.collection('students' if p.role=='student' else 'users').document(p.uid)
        @firestore.transactional
        def finish(tx):
            receipt=(target.get(transaction=tx,field_paths=['state','mode','genre','profile']) if STAGE_QUEUE else target.get(transaction=tx)).to_dict()
            if receipt.get('state')=='ready':return
            if STAGE_QUEUE and receipt.get('state')!='result_ready':raise HTTPException(409,'Story result needs recovery.')
            # Students never use the family-profile branch; avoid reading the
            # unrelated user document as part of their stats transaction.
            account={} if STAGE_QUEUE and p.role=='student' else (user_ref.get(transaction=tx).to_dict() or {})
            stats=account if stats_ref.path==user_ref.path else (stats_ref.get(transaction=tx).to_dict() or {})
            date=now().date().isoformat();activity=[dict(x) for x in stats.get('readingActivity',[]) if isinstance(x,dict)]
            day=next((x for x in activity if x.get('date')==date),None)
            if day is None:day={'date':date,'storiesGenerated':0,'timeSpent':0};activity.append(day)
            day['storiesGenerated']=int(day.get('storiesGenerated',0))+1
            updates={'storiesGenerated':int(stats.get('storiesGenerated',0))+1,'readingActivity':activity,'lastActive':now()}
            if receipt['mode']!='read':updates['writingStartersGenerated']=int(stats.get('writingStartersGenerated',0))+1
            genre=receipt.get('genre','')
            if genre:
                for field in ('favoriteGenres','genresExplored'):
                    genres=stats.get(field,{})
                    genres=dict(genres) if isinstance(genres,dict) else {}
                    genres[genre]=int(genres.get(genre,0))+1;updates[field]=genres
            if receipt.get('profile') and p.role not in {'student','teacher','school_admin','admin'}:
                profiles=[dict(x) for x in account.get('familyProfiles',[])];child=next((x for x in profiles if x.get('name')==receipt['profile']),None)
                if child is None:raise HTTPException(409,'The selected reader profile changed. Please contact support.')
                child['storiesGenerated']=int(child.get('storiesGenerated',0))+1
                child_activity=[dict(x) for x in child.get('readingActivity',[]) if isinstance(x,dict)]
                child_day=next((x for x in child_activity if x.get('date')==date),None)
                if child_day is None:child_day={'date':date,'storiesGenerated':0,'timeSpent':0};child_activity.append(child_day)
                child_day['storiesGenerated']=int(child_day.get('storiesGenerated',0))+1;child['readingActivity']=child_activity
                genres=dict(child.get('favoriteGenres',{}));genres[genre]=int(genres.get(genre,0))+1;child['favoriteGenres']=genres
                child['recentActivity']=[*child.get('recentActivity',[])[-179:],now().isoformat()]
                updates['familyProfiles']=profiles
            tx.set(stats_ref,updates,merge=True)
            tx.update(target,{'state':'ready','completedAt':now()} if STAGE_QUEUE else {'state':'ready','result':result,'completedAt':now()})
        return finish(self.db.transaction(max_attempts=20))
    @serial_stats
    def complete_reading(self,p,key,seconds):
        from firebase_admin import firestore
        target=self.ref(p.uid,key);stats_ref=self.db.collection('students' if p.role=='student' else 'users').document(p.uid)
        @firestore.transactional
        def finish(tx):
            receipt=target.get(transaction=tx).to_dict()
            if not receipt or receipt.get('uid')!=p.uid or receipt.get('state')!='ready':raise HTTPException(403,'This reading activity is unavailable.')
            if receipt.get('mode')!='read':return {'ok':True,'addedSeconds':0}
            stats=stats_ref.get(transaction=tx).to_dict() or {}
            # Multiple callbacks/tabs report cumulative time; count only the greatest confirmed total.
            wall=max(0,int((now()-receipt['completedAt']).total_seconds()))
            total=min(seconds,wall,7200)
            if total<=0:return {'ok':True,'addedSeconds':0}
            previous=int(receipt.get('readSeconds',0));delta=max(0,total-previous)
            first=not receipt.get('readCounted',False)
            if not first and not delta:return {'ok':True,'addedSeconds':0}
            date=now().date().isoformat();activity=[dict(x) for x in stats.get('readingActivity',[]) if isinstance(x,dict)]
            day=next((x for x in activity if x.get('date')==date),None)
            if day is None:day={'date':date,'storiesGenerated':0,'timeSpent':0};activity.append(day)
            day['timeSpent']=int(day.get('timeSpent',0))+delta
            updates={'readingActivity':activity,'totalReadingTime':int(stats.get('totalReadingTime',0))+delta,'storiesRead':int(stats.get('storiesRead',0))+int(first),'lastReadDate':date,'lastRead':now().isoformat()}
            if stats.get('lastReadDate')!=date:
                yesterday=(now()-timedelta(days=1)).date().isoformat();updates['readingStreak']=int(stats.get('readingStreak',0))+1 if stats.get('lastReadDate')==yesterday else 1
            profile=receipt.get('profile')
            if profile and p.role not in {'student','teacher','school_admin','admin'}:
                profiles=[dict(x) for x in stats.get('familyProfiles',[])];child=next((x for x in profiles if x.get('name')==profile),None)
                if child:
                    arr=[dict(x) for x in child.get('readingActivity',[])];row=next((x for x in arr if x.get('date')==date),None)
                    if row is None:row={'date':date,'timeSpent':0};arr.append(row)
                    row['timeSpent']=int(row.get('timeSpent',0))+delta;child['readingActivity']=arr
                    buckets=list(child.get('readingTime',[0,0,0,0]));buckets=(buckets+[0]*4)[:4];buckets[0]+=delta;child['readingTime']=buckets
                    if child.get('lastReadDate')!=date:
                        yesterday=(now()-timedelta(days=1)).date().isoformat();child['readingStreak']=int(child.get('readingStreak',0))+1 if child.get('lastReadDate')==yesterday else 1
                    child['lastReadDate']=date
                    updates['familyProfiles']=profiles
            tx.set(stats_ref,updates,merge=True);tx.update(target,{'readSeconds':max(total,previous),'readCounted':True})
            return {'ok':True,'addedSeconds':delta}
        return finish(self.db.transaction(max_attempts=20))

def read_recording(identity,principal,path):
    from firebase_admin import storage
    from google.api_core.exceptions import NotFound
    match=re.fullmatch(r'recordings/([A-Za-z0-9_-]{1,128})/([A-Za-z0-9_.-]{1,200})',path)
    if not match:raise HTTPException(422,'This recording path is invalid.')
    owner=match.group(1)
    if principal.uid!=owner and principal.role!='admin':
        pupil=identity.db.collection('students').document(owner).get().to_dict() or {}
        school=pupil.get('schoolId') or pupil.get('orgId')
        allowed=bool(school and principal.role=='school_admin' and principal.school_id==school)
        if school and principal.role=='teacher':
            teacher=identity.db.collection('teachers').document(principal.uid).get().to_dict() or {}
            allowed=(teacher.get('schoolId') or teacher.get('orgId'))==school and (teacher.get('className')==pupil.get('className') or pupil.get('className') in teacher.get('classes',[]))
        if not allowed:raise HTTPException(403,'This recording is not available to your account or class.')
    blob=storage.bucket(app=identity.app).blob(path)
    try:
        blob.reload(timeout=5,retry=None)
        if not str(blob.content_type).startswith('audio/') or not blob.size or blob.size>30*1024*1024:raise HTTPException(404,'This recording is unavailable.')
        audio=blob.download_as_bytes(start=0,end=30*1024*1024,timeout=10,retry=None)
        if len(audio)>30*1024*1024:raise HTTPException(404,'This recording is unavailable.')
        return audio,blob.content_type
    except NotFound:raise HTTPException(404,'This recording is unavailable.')

class RecordingRequest(BaseModel):
    path:str=Field(min_length=1,max_length=350)

class ReadingCompletion(BaseModel):
    generationId:str=Field(min_length=8,max_length=128,pattern=r'^[A-Za-z0-9_-]+$')
    durationSeconds:int=Field(ge=0,le=7200)

class RequestSecurity:
    def __init__(self):
        self._identity=None;self._ledger=None;self.quota=ExistingAllowances();self.flights={}
        self.auth_slots=asyncio.Semaphore(32);self.active=0;self.generation_active=0;self.rates={}
        self.ledger_executor=ThreadPoolExecutor(max_workers=24,thread_name_prefix="ysw-ledger") if STAGE_QUEUE else None
        # Pipeline bounded authentication, ledger, allowance and provider phases.
        # Provider I/O has its own smaller permit pool; a request in allowance I/O
        # therefore need not displace a usable provider permit.
        self.generation_limit=stage_int('YSW_GENERATION_CONCURRENCY',96,8,96) if STAGE_QUEUE else 16
        self.generation_active_limit=self.generation_limit if STAGE_QUEUE else 32
        self.generation_slots=asyncio.Semaphore(self.generation_limit)
        self.admission=GenerationAdmission(self.generation_active_limit,
            stage_int('YSW_GENERATION_WAITERS',256,32,256),
            stage_int('YSW_ADMISSION_WAIT_SECONDS',85,1,90)) if STAGE_QUEUE else None

    async def ledger_call(self,fn,*args,**kwargs):
        if self.ledger_executor is None:return await asyncio.to_thread(fn,*args,**kwargs)
        return await asyncio.get_running_loop().run_in_executor(self.ledger_executor,partial(fn,*args,**kwargs))

    @property
    def identity(self):
        if self._identity is None:self._identity=FirebaseIdentity()
        return self._identity
    @property
    def ledger(self):
        if self._ledger is None:self._ledger=FirestoreLedger(self.identity.db)
        return self._ledger
    async def principal(self,request):
        bearer=request.headers.get('authorization','')
        if not bearer.startswith('Bearer ') or not (1<=len(bearer[7:])<=8192):raise HTTPException(401,'Please sign in.',headers={'WWW-Authenticate':'Bearer'})
        started=time.monotonic()
        try:await asyncio.wait_for(self.auth_slots.acquire(),5)
        except asyncio.TimeoutError:
            stage_timing('auth_slot',started,'timeout')
            raise HTTPException(503,'Sign-in checks are busy. Please try again shortly.')
        stage_timing('auth_slot',started)
        work_started=time.monotonic();outcome='error'
        try:
            p=await asyncio.to_thread(self.identity.resolve,bearer[7:]);outcome='ok'
        finally:
            self.auth_slots.release();stage_timing('auth',work_started,outcome)
        return p,bearer[7:]
    async def handle(self,request,call_next):
        if request.url.path not in PROTECTED or request.method=='OPTIONS':return await call_next(request)
        is_generation=request.url.path=='/generate'
        admitted_outer=False
        if is_generation and self.admission is not None:
            # Reject missing/malformed credentials without keeping a waiting connection.
            bearer=request.headers.get('authorization','')
            if not bearer.startswith('Bearer ') or not (1<=len(bearer[7:])<=8192):
                return JSONResponse({'detail':'Please sign in.'},401,headers={'WWW-Authenticate':'Bearer'})
            try:
                await self.admission.acquire()
                admitted_outer=True
            except HTTPException as exc:
                return JSONResponse({'detail':exc.detail},exc.status_code,headers=exc.headers)
        if self.active>=(192 if STAGE_QUEUE else 64) or (is_generation and self.generation_active>=self.generation_active_limit):
            if admitted_outer:self.admission.release()
            stage_timing('admission',time.monotonic(),'active_limit',active=self.active,generation_active=self.generation_active)
            headers={'Retry-After':'5'}
            if STAGE_QUEUE:headers['X-YSW-Busy-Reason']='active_limit'
            return JSONResponse({'detail':'The service is busy. Please try again shortly.'},503,headers=headers)
        self.active+=1
        if is_generation:self.generation_active+=1
        try:
            p,token=await self.principal(request);request.state.principal=p
            parts=[];size=0
            async for chunk in request.stream():
                size+=len(chunk)
                if size>MAX_BODY:raise HTTPException(413,'This request is too large.')
                parts.append(chunk)
            body=b''.join(parts)
            request._body=body
            window=time.monotonic();recent=[t for t in self.rates.get(p.uid,[]) if window-t<60]
            if len(recent)>=120:raise HTTPException(429,'Please pause before requesting more activities.',headers={'Retry-After':'30'})
            if len(self.rates)>4096:self.rates.clear()
            self.rates[p.uid]=[*recent,window]
            try:data=json.loads(body)
            except (ValueError,TypeError):raise HTTPException(400,'Please submit a valid story request.')
            if not isinstance(data,dict):raise HTTPException(422,'Please submit a valid story request.')
            if request.url.path=='/generate':return await self.generate(request,call_next,p,token,data)
            if request.url.path not in {'/moderate','/reading/complete','/recordings/read'}:
                generation_id=request.headers.get('x-story-generation','')
                if not re.fullmatch(r'[A-Za-z0-9_-]{8,128}',generation_id):raise HTTPException(403,'Open your story before using this activity.')
                context=await self.ledger_call(self.ledger.context,p,generation_id)
                if request.url.path in {'/tts','/generate_questions','/generate_phonics','/generate_image'}:
                    given=clean_story(data.get('text') if request.url.path=='/tts' else data.get('story'))
                    original=clean_story(context.get('result',{}).get('story',''))
                    if not given or given not in original:raise HTTPException(403,'This activity must use your generated story.')
                    if request.url.path=='/tts' and given not in [original,*[original[i:i+3000].strip() for i in range(0,len(original),3000)]]:raise HTTPException(403,'Narration must use a complete story or its normal audio sections.')
                if STAGE_QUEUE and request.url.path=='/generate_questions':
                    from main import QuestionRequest
                    from pydantic import ValidationError
                    try: q=QuestionRequest.model_validate(data)
                    except ValidationError: raise HTTPException(422,'Check your comprehension request.')
                    result=context.get('result',{})
                    settings=result.get('readingSettings',{})
                    prepared=result.get('_stagingPreparedQuestions')
                    if (prepared and prepared_story_text(given)==prepared_story_text(original) and (q.questionMode or 'multiple_choice').strip().lower()=='multiple_choice'
                        and (q.numQuestions or 3)==3 and (q.ageGroup or '6-9 years old')==settings.get('ageGroup')
                        and q.readingLevel==settings.get('readingLevel')):
                        stage_timing('prepared_comprehension',time.monotonic())
                        return JSONResponse(prepared,headers={'Cache-Control':'no-store'})
                if request.url.path=='/tts_phonics' and not re.fullmatch(r"[A-Za-z][A-Za-z’'-]{0,49}",str(data.get('word',''))):raise HTTPException(422,'Please choose one practice word.')
                if request.url.path=='/mark_constructed_answer' and len(json.dumps(data.get('answerGuidance',{})))>16000:raise HTTPException(422,'Answer guidance is too long.')
            response=await call_next(request)
            response.headers.setdefault('Cache-Control','no-store')
            return response
        except HTTPException as exc:return JSONResponse({'detail':exc.detail},exc.status_code,headers=exc.headers)
        except Exception:return JSONResponse({'detail':'The service is temporarily unavailable. Please try again later.'},503)
        finally:
            self.active-=1
            if is_generation:self.generation_active-=1
            if admitted_outer:self.admission.release()
    async def generate(self,request,call_next,p,token,data):
        # Validate before consuming credits; use the same model the real endpoint uses.
        from main import StoryRequest
        from pydantic import ValidationError
        try:StoryRequest.model_validate(data)
        except ValidationError:raise HTTPException(422,'Please check your story choices and shorten any very long text.')
        key=request.headers.get('idempotency-key','')
        if not re.fullmatch(r'[A-Za-z0-9_-]{8,128}',key):raise HTTPException(400,'A valid story request ID is required.')
        profile=data.get('readerProfile','') or ''
        if len(profile)>200:raise HTTPException(422,'Reader name is too long.')
        profiles=p.data.get('familyProfiles',[])
        family_account=p.role not in {'student','teacher','school_admin','admin'} and (p.role in {'family','family_lite','big_family'} or 'family' in str((p.data.get('subscription') or {}).get('packageKey','')).lower() or bool(profiles) or int((p.data.get('entitlements') or {}).get('concurrentUsers',1))>1)
        if family_account and (not profile or not any(x.get('name')==profile for x in profiles)):raise HTTPException(403,'Choose a reader from your own account.')
        if not family_account:profile=''  # Personal/school URLs carry a display name, not a family child identity.
        mode=data.get('generationMode','read')
        if mode!='read' and p.role not in {'student','teacher','school_admin','admin'}:raise HTTPException(403,'Writing practice is available to school accounts.')
        fingerprint=digest(json.dumps(data,sort_keys=True,separators=(',',':')))
        flight_key=p.uid+':'+key
        if flight_key in self.flights:
            old_fingerprint,pending=self.flights[flight_key]
            if fingerprint!=old_fingerprint:raise HTTPException(409,'This request ID was already used for different choices.')
            status,payload=await asyncio.shield(pending);return JSONResponse(public_story(payload),status)
        pending=asyncio.get_running_loop().create_future();self.flights[flight_key]=(fingerprint,pending)
        status,payload=503,{'detail':'The story request could not be completed.'}
        owner=False;quota_confirmed=False;admitted=False;result_stored=False;phase='claim'
        try:
            started=time.monotonic()
            try:await asyncio.wait_for(self.generation_slots.acquire(),30)
            except asyncio.TimeoutError:
                stage_timing('generation_slot',started,'timeout')
                headers={'Retry-After':'5'}
                if STAGE_QUEUE:headers['X-YSW-Busy-Reason']='generation_slot_timeout'
                raise HTTPException(503,'Story creation is busy. Please try again shortly.',headers=headers)
            admitted=True;stage_timing('generation_slot',started)
            journey_started=time.monotonic()
            started=time.monotonic()
            owner,receipt=await self.ledger_call(self.ledger.start,p,key,fingerprint,profile,mode,str(data.get('genre','')))
            stage_timing('ledger_claim',started)
            if not owner:
                if receipt.get('state')=='result_ready':
                    await self.quota.finish(p,token,key,'commit')
                    await self.ledger_call(self.ledger.finish_generation,p,key,receipt['result'])
                    status,payload=200,receipt['result'];return JSONResponse(public_story(payload),status)
                if receipt.get('state')=='release_pending':
                    await self.quota.finish(p,token,key,'release')
                    status=int(receipt.get('generationErrorStatus',500));payload={'detail':'The story could not be generated. Please try again later.','newRequestAllowed':True}
                    await self.ledger_call(self.ledger.update,p,key,state='failed',errorStatus=status,error=payload['detail'],newRequestAllowed=True)
                    return JSONResponse(payload,status)
                if receipt.get('state')=='ready':status,payload=200,receipt['result'];return JSONResponse(public_story(payload),status)
                if receipt.get('state')=='failed':status,payload=receipt.get('errorStatus',503),{'detail':receipt.get('error','This request could not be completed.'),'newRequestAllowed':bool(receipt.get('newRequestAllowed',False))};return JSONResponse(payload,status)
                raise HTTPException(409,'This story request is already in progress or needs support. Do not submit a second request.',headers={'Retry-After':'5'})
            if not STAGE_QUEUE or receipt.get('state')!='debit_started':
                await self.ledger_call(self.ledger.update,p,key,state='debit_started')
            # Stable receipt IDs make allowance retries safe; providers are not retried.
            phase='reserve'
            await self.quota.consume(p,token,key)
            quota_confirmed=True;phase='provider'
            await self.ledger_call(self.ledger.update,p,key,state='generating')
            started=time.monotonic()
            response=await call_next(request);raw=b''.join([chunk async for chunk in response.body_iterator])
            stage_timing('story_provider_path',started,str(response.status_code))
            if response.status_code!=200:
                quota_confirmed=False;phase='release';generation_error=response.status_code
                await self.quota.finish(p,token,key,'release')
                quota_confirmed=True
                status=response.status_code;payload={'detail':'The story could not be generated. Please try again later.','newRequestAllowed':True}
                await self.ledger_call(self.ledger.update,p,key,state='failed',errorStatus=status,error=payload['detail'],newRequestAllowed=True)
                return JSONResponse(payload,status,headers={k:v for k,v in response.headers.items() if k.lower()=='retry-after'})
            payload=json.loads(raw);payload['generationId']=key
            started=time.monotonic()
            await self.ledger_call(self.ledger.update,p,key,state='result_ready',result=payload)
            stage_timing('ledger_result_ready',started)
            result_stored=True;quota_confirmed=False
            await self.quota.finish(p,token,key,'commit')
            quota_confirmed=True
            await self.ledger_call(self.ledger.finish_generation,p,key,payload)
            status=200;stage_timing('generation_complete',journey_started)
            return JSONResponse(public_story(payload),status,headers={'Cache-Control':'no-store'})
        except asyncio.CancelledError:
            if owner and not result_stored:
                recovery='reserve_uncertain' if phase=='reserve' else 'release_pending' if phase in {'provider','release'} else 'started'
                await asyncio.shield(self.ledger_call(self.ledger.update,p,key,state=recovery,generationErrorStatus=503))
            raise
        except HTTPException as exc:
            status,payload=exc.status_code,{'detail':exc.detail}
            if owner and not result_stored:
                if phase=='reserve' and status in (503,504):
                    await self.ledger_call(self.ledger.update,p,key,state='reserve_uncertain',errorStatus=status,error=exc.detail)
                elif phase=='release' and status in (503,504):
                    await self.ledger_call(self.ledger.update,p,key,state='release_pending',generationErrorStatus=generation_error,errorStatus=status,error=exc.detail)
                else:await self.ledger_call(self.ledger.update,p,key,state='failed',errorStatus=status,error=exc.detail)
            raise
        finally:
            if admitted:self.generation_slots.release()
            if quota_confirmed or status in (200,400,401,403,422,429):
                await self.ledger_call(self.ledger.unlock,p,key)
            if not pending.done():pending.set_result((status,payload))
            self.flights.pop(flight_key,None)

security=RequestSecurity()

def install_security(app):
    @app.on_event('shutdown')
    async def close_allowance_http():
        close=getattr(security.quota,'close',None)
        if close:await close()
        if security.ledger_executor is not None:security.ledger_executor.shutdown(wait=False)
    app.middleware('http')(security.handle)
    from provider_pool import ProviderPool
    recording_pool=ProviderPool(workers=2,waiters=128,queue_timeout=10,work_timeout=20)
    @app.post('/recordings/read')
    async def private_recording(body:RecordingRequest,request:Request):
        audio,content_type=await recording_pool.call(read_recording,security.identity,request.state.principal,body.path)
        return Response(audio,media_type=content_type,headers={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff'})
    @app.get('/health')
    async def health():return {'status':'ok'}
    @app.post('/reading/complete')
    async def complete_reading(body:ReadingCompletion,request:Request):
        return await asyncio.to_thread(security.ledger.complete_reading,request.state.principal,body.generationId,body.durationSeconds)


