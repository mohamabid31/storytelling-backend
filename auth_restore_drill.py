"""Complete synthetic staging Auth recovery drill; hard refuses production."""
import asyncio,base64,hashlib,json,os,time,uuid
from fastapi import Request,HTTPException
from pydantic import BaseModel,Field
from request_security import security
PROJECT='ysw-january-staging'
def unbase64(value):
 return base64.b64decode(value+'='*((-len(value))%4),altchars=b'-_',validate=True)
class Execute(BaseModel):
 job:str=Field(pattern=r'^[a-f0-9]{32}$')
 confirmedProbeLogin:bool
def context():
 from firebase_admin import auth,firestore,storage
 app=security.identity.app
 if app.project_id!=PROJECT or os.getenv('YSW_ENV')!='staging':raise RuntimeError('Staging only')
 bucket=storage.bucket(app=app)
 if bucket.name!=PROJECT+'.firebasestorage.app':raise RuntimeError('Wrong staging bucket')
 return app,auth,firestore.client(app=app),bucket
def rows(app,auth):
 return [{'uid':u.uid,'email':u.email,'emailVerified':u.email_verified,'displayName':u.display_name,'phoneNumber':u.phone_number,'photoURL':u.photo_url,'disabled':u.disabled,'customClaims':u.custom_claims,'createdAt':u.user_metadata.creation_timestamp,'lastSignInAt':u.user_metadata.last_sign_in_timestamp,'passwordHash':u.password_hash,'passwordSalt':u.password_salt,'providers':sorted(p.provider_id for p in u.provider_data)} for u in auth.list_users(max_results=1000,app=app).iterate_all()]
def imports(auth,data):
 return [auth.ImportUserRecord(uid=r['uid'],email=r['email'],email_verified=r['emailVerified'],display_name=r['displayName'],phone_number=r['phoneNumber'],photo_url=r['photoURL'],disabled=r['disabled'],custom_claims=r['customClaims'],user_metadata=auth.UserMetadata(creation_timestamp=r['createdAt'],last_sign_in_timestamp=r['lastSignInAt']),password_hash=unbase64(r['passwordHash']),password_salt=unbase64(r['passwordSalt'])) for r in data]
def algorithm(auth,c):
 if c.get('algorithm')!='SCRYPT':raise RuntimeError('Unexpected established hash algorithm')
 return auth.UserImportHash.scrypt(key=unbase64(c['signerKey']),rounds=int(c['rounds']),memory_cost=int(c['memoryCost']),salt_separator=unbase64(c['saltSeparator']))
def prepare(witness):
 from google.auth.transport.requests import AuthorizedSession
 app,auth,db,bucket=context();data=rows(app,auth)
 if len(data)!=567 or any(not r['email'] or not r['email'].endswith('@example.invalid') or r['providers']!=['password'] or not r['passwordHash'] or not r['passwordSalt'] for r in data):raise HTTPException(409,'Directory differs from audited 567 synthetic password-only accounts; no account removed')
 with AuthorizedSession(app.credential.get_credential()) as s:
  q=s.get('https://identitytoolkit.googleapis.com/admin/v2/projects/'+PROJECT+'/config',timeout=30);q.raise_for_status();config=q.json()['signIn']['hashConfig']
 alg=algorithm(auth,config);imports(auth,data) # Validate all records before any changes.
 job=uuid.uuid4().hex;path='readiness-auth-restore-v24/'+job+'/snapshot.json';blob=bucket.blob(path);payload=json.dumps({'project':PROJECT,'hashConfig':config,'users':data},sort_keys=True,separators=(',',':')).encode();digest=hashlib.sha256(payload).hexdigest()
 blob.cache_control='private, no-store';blob.upload_from_string(payload,content_type='application/json',if_generation_match=0,timeout=30);blob.reload(timeout=20)
 if blob.metadata and blob.metadata.get('firebaseStorageDownloadTokens'):raise RuntimeError('Backup must have no public token')
 if hashlib.sha256(blob.download_as_bytes(timeout=30)).hexdigest()!=digest:raise RuntimeError('Private backup verification failed')
 source=next(r for r in data if r['uid']==witness);probe={**source,'uid':'authrestore-probe-'+job,'email':'authrestore-probe-'+job+'@example.invalid'}
 result=auth.import_users(imports(auth,[probe]),hash_alg=alg,app=app)
 if result.failure_count:raise RuntimeError('Probe import rejected; originals unchanged')
 db.document('_readinessAuthRestoreJobs/'+job).set({'phase':'prepared','backupPath':path,'sha256':digest,'count':len(data),'probeUid':probe['uid'],'probeEmail':probe['email'],'createdAt':time.time()})
 return {'job':job,'count':len(data),'backupVerified':True,'backupTokenAbsent':True,'probeEmail':probe['email'],'probeUid':probe['uid'],'originalAccountsChanged':False}
def execute(job):
 app,auth,db,bucket=context();ref=db.document('_readinessAuthRestoreJobs/'+job);state=ref.get().to_dict() or {}
 if state.get('phase')!='prepared':raise HTTPException(409,'Prepared job required')
 blob=bucket.blob(state['backupPath']);payload=blob.download_as_bytes(timeout=30)
 if hashlib.sha256(payload).hexdigest()!=state['sha256']:raise RuntimeError('Backup changed; refusing recovery drill')
 backup=json.loads(payload)
 if backup['project']!=PROJECT:raise RuntimeError('Wrong backup target')
 data=backup['users'];alg=algorithm(auth,backup['hashConfig']);records=imports(auth,data);original={x['uid'] for x in data};current={x['uid'] for x in rows(app,auth)}
 if current!=original|{state['probeUid']}:raise HTTPException(409,'Directory changed since backup; originals not removed')
 ref.update({'phase':'restoring','startedAt':time.time()});t=time.monotonic();deleted=None
 # Always attempt restoration, including if deletion only partially succeeds.
 result=None
 try:
  deleted=auth.delete_users(sorted(current),app=app)
  result=auth.import_users(records,hash_alg=alg,app=app)
 finally:
  if result is None or result.failure_count:
   result=auth.import_users(records,hash_alg=alg,app=app)
  ref.update({'phase':'imported' if result and not result.failure_count else 'restore-failed','importSuccess':result.success_count if result else 0,'importFailure':result.failure_count if result else len(records)})
 restored=rows(app,auth)
 def canonical(r):return {k:(unbase64(v).hex() if k in {'passwordHash','passwordSalt'} else v) for k,v in r.items() if k!='lastSignInAt'}
 expected={r['uid']:canonical(r) for r in data};actual={r['uid']:canonical(r) for r in restored};matches=expected==actual
 out={'scope':'Complete managed synthetic staging Auth directory backup/delete/import/verify; no production, Firestore application data, provider or paid AI changes','originalAccounts':len(data),'deletedIncludingProbe':deleted.success_count if deleted else 0,'deleteErrors':deleted.failure_count if deleted else 1,'restoredAccounts':len(restored),'importSuccess':result.success_count,'importErrors':result.failure_count,'allUidsEmailsHashesSaltsClaimsFlagsCreationAndProvidersMatch':matches,'restoreSeconds':round(time.monotonic()-t,3),'backupVerified':True,'backupPrivateTokenAbsent':True,'passed':matches and deleted is not None and deleted.failure_count==0 and result.failure_count==0}
 ref.update({'phase':'complete' if out['passed'] else 'verification-failed','safeResult':out});return out
def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!=PROJECT:raise RuntimeError('Staging required')
 lock=asyncio.Lock()
 @app.post('/_readiness/auth-restore/prepare')
 async def prep(request:Request):
  p,_=await security.principal(request)
  if p.role!='admin':raise HTTPException(403,'Assessment administrator required')
  async with lock:return await asyncio.to_thread(prepare,p.uid)
 @app.post('/_readiness/auth-restore/execute')
 async def perform(body:Execute,request:Request):
  p,_=await security.principal(request)
  if p.role!='admin':raise HTTPException(403,'Assessment administrator required')
  if body.confirmedProbeLogin is not True:raise HTTPException(409,'Verify existing password on imported probe before restoring')
  async with lock:return await asyncio.to_thread(execute,body.job)
