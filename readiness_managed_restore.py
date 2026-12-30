"""Disposable managed restore drill. Isolated staging only; no production routes."""
import asyncio,time,uuid,json,hashlib,os
from urllib.parse import quote
from fastapi import HTTPException,Request
PROJECT='ysw-january-staging'
BUCKET=PROJECT+'.firebasestorage.app'
ROOT='https://firestore.googleapis.com/v1/projects/'+PROJECT+'/databases/'
JOBS='_readinessManagedRestoreJobs'

def validate(env):
 if env.get('YSW_ENV')!='staging' or env.get('FIREBASE_PROJECT_ID')!=PROJECT or env.get('FIREBASE_STORAGE_BUCKET')!=BUCKET:
  raise RuntimeError('Exact isolated staging configuration required')
 if env.get('FIRESTORE_EMULATOR_HOST') or env.get('FIREBASE_AUTH_EMULATOR_HOST'):raise RuntimeError('Managed staging required')

def target_name(job):
 target=job.get('target','')
 if not target.startswith('ysw-restore-drill-') or target=='(default)' or job.get('project')!=PROJECT:
  raise RuntimeError('Refusing unsafe restore target')
 return target

def request_json(session,method,url,**kw):
 r=getattr(session,method)(url,timeout=30,**kw)
 if not 200<=r.status_code<300:raise RuntimeError('Managed API status '+str(r.status_code))
 return r.json() if r.content else {}

def count_collections(client,names):
 return {name:int(client.collection(name).count(alias='n').get(timeout=30)[0][0].value) for name in names}

def start(fb):
 from google.auth.transport.requests import AuthorizedSession
 from firebase_admin import firestore
 from readiness_review_20261229 import probe_access
 access=probe_access(fb)
 required=['datastore.databases.export','datastore.databases.import','datastore.databases.create']
 if not all(access.get('projectPermissions',{}).get(p) for p in required):raise HTTPException(403,'Staging export/import/create permissions are still missing')
 db=firestore.client(app=fb);job_id=str(int(time.time()))+'-'+uuid.uuid4().hex[:8]
 marker=db.collection('_readinessManagedRestoreMarkers').document(job_id)
 marker.set({'purpose':'Synthetic managed recovery verification','nonce':uuid.uuid4().hex,'created':int(time.time())})
 names=sorted(c.id for c in db.collections())
 if JOBS not in names:names.append(JOBS)
 job={'id':job_id,'project':PROJECT,'target':'ysw-restore-drill-'+job_id,'prefix':'gs://'+BUCKET+'/readiness-managed-restore/'+job_id+'/export','phase':'preparing','created':int(time.time()),'collections':sorted(names),'checks':[]}
 ref=db.collection(JOBS).document(job_id);ref.create(job)
 session=AuthorizedSession(fb.credential.get_credential())
 try:
  job['sourceCounts']=count_collections(db,job['collections'])
  indexes=request_json(session,'get',ROOT+'(default)/collectionGroups/-/indexes').get('indexes',[])
  job['sourceIndexes']=[{k:v for k,v in x.items() if k in ['name','fields','queryScope','apiScope']} for x in indexes]
  ref.set(job)
  op=request_json(session,'post',ROOT+'(default):exportDocuments',json={'outputUriPrefix':job['prefix']})
  job.update(phase='exporting',operation=op['name']);ref.set(job)
  return job
 finally:session.close()

def advance(fb,job_id):
 from google.auth.transport.requests import AuthorizedSession
 from google.cloud import firestore as gc_firestore
 from firebase_admin import firestore,storage
 if not job_id or len(job_id)>80 or any(c not in '0123456789abcdef-' for c in job_id):raise HTTPException(422,'Invalid assessment job')
 db=firestore.client(app=fb);ref=db.collection(JOBS).document(job_id);job=ref.get(timeout=15).to_dict()
 if not job:raise HTTPException(404,'Assessment job not found')
 target=target_name(job);session=AuthorizedSession(fb.credential.get_credential())
 try:
  if job['phase'] in ['complete','failed']:return job
  if job['phase'] in ['exporting','creating_target','importing','deleting_target']:
   op=request_json(session,'get','https://firestore.googleapis.com/v1/'+job['operation'])
   if not op.get('done'):return {**job,'operationProgress':op.get('metadata',{})}
   if op.get('error'):
    job.update(phase='failed',error=op['error']);ref.set(job);return job
   if job['phase']=='exporting':
    job['exportResult']=op.get('response',{});job['exportProgress']=op.get('metadata',{});job['prefix']=op.get('response',{}).get('outputUriPrefix',job['prefix'])
    # This API only creates a new named staging database. Never writes to source.
    ref.update({'phase':'creating_target_started'})
    created=request_json(session,'post',ROOT.rstrip('/'),params={'databaseId':target},json={'locationId':'europe-west2','type':'FIRESTORE_NATIVE','deleteProtectionState':'DELETE_PROTECTION_DISABLED'})
    job.update(phase='creating_target',operation=created['name'])
   elif job['phase']=='creating_target':
    ref.update({'phase':'import_started'})
    imported=request_json(session,'post',ROOT+target+':importDocuments',json={'inputUriPrefix':job['prefix']})
    job.update(phase='importing',operation=imported['name'])
   elif job['phase']=='importing':
    job['importProgress']=op.get('metadata',{});job['phase']='verifying'
   else:
    q=session.get(ROOT+target,timeout=15)
    job['checks'].append({'name':'disposable_restore_database_removed','passed':q.status_code==404})
    job['phase']='complete';job['passed']=all(x['passed'] for x in job['checks'])
   ref.set(job);return job
  if job['phase']=='verifying':
   restored=gc_firestore.Client(project=PROJECT,credentials=fb.credential.get_credential(),database=target)
   target_counts=count_collections(restored,job['collections']);job['targetCounts']=target_counts
   job['checks'].append({'name':'all_top_level_collection_counts_match','passed':target_counts==job['sourceCounts']})
   left=db.collection('_readinessManagedRestoreMarkers').document(job_id).get().to_dict();right=restored.collection('_readinessManagedRestoreMarkers').document(job_id).get().to_dict()
   job['checks'].append({'name':'recovery_marker_exact','passed':left==right})
   # Verify representative application fields without reading credential fields.
   fields=['role','schoolId','storiesGenerated','storiesRead','readingActivity','totalReadingTime','savedStories','savedWriting','recordings','subscription','entitlements']
   samples=[]
   for group in ['users','students','schools','teachers','storyRequests','allowanceRequests']:
    docs=list(db.collection(group).limit(3).select(fields).stream(timeout=30))
    for d in docs:
     original=d.to_dict();copy=restored.document(d.reference.path).get(field_paths=fields,timeout=20).to_dict()
     samples.append({'collection':group,'passed':original==copy})
   job['applicationSamples']=samples;job['checks'].append({'name':'representative_application_fields_match','passed':bool(samples) and all(x['passed'] for x in samples)})
   # Composite indexes are configuration; managed document exports do not include them.
   copied=[]
   for index in job['sourceIndexes']:
    group=index['name'].split('/collectionGroups/')[1].split('/')[0]
    body={k:v for k,v in index.items() if k in ['fields','queryScope','apiScope']}
    result=request_json(session,'post',ROOT+target+'/collectionGroups/'+group+'/indexes',json=body)
    copied.append(result['name'])
   job['indexOperations']=copied
   bucket=storage.bucket(app=fb);objects=list(bucket.list_blobs(prefix='recordings/',max_results=101))
   if len(objects)>100 or sum(int(x.size or 0) for x in objects)>100*1024*1024:raise RuntimeError('Recording drill bounded size exceeded')
   bucket.reload(timeout=15)
   uniform=bucket.iam_configuration.uniform_bucket_level_access_enabled
   def private_copy(source,destination,generation,content_type,metadata):
    params={'ifGenerationMatch':'0','ifSourceGenerationMatch':str(generation)}
    if not uniform:params['destinationPredefinedAcl']='private'
    return request_json(session,'post','https://storage.googleapis.com/storage/v1/b/'+BUCKET+'/o/'+quote(source,safe='')+'/copyTo/b/'+BUCKET+'/o/'+quote(destination,safe=''),params=params,json={'metadata':metadata,'contentType':content_type})
   recording_checks=[]
   for blob in objects:
    if not blob.name.startswith('recordings/') or not str(blob.content_type).startswith('audio/'):continue
    backup='readiness-managed-restore/'+job_id+'/recordings/'+blob.name
    restored_path='readiness-managed-restored/'+job_id+'/'+blob.name
    metadata={k:v for k,v in (blob.metadata or {}).items() if k.lower()!='firebasestoragedownloadtokens'}
    copy=private_copy(blob.name,backup,blob.generation,blob.content_type,metadata)
    back=private_copy(backup,restored_path,copy['generation'],blob.content_type,metadata)
    exact=bool(blob.crc32c) and blob.crc32c==copy.get('crc32c')==back.get('crc32c') and blob.size==int(copy['size'])==int(back['size'])
    tokens_absent='firebaseStorageDownloadTokens' not in copy.get('metadata',{}) and 'firebaseStorageDownloadTokens' not in back.get('metadata',{})
    recording_checks.append({'passed':exact and tokens_absent,'bytes':blob.size,'backupPath':backup,'restoredPath':restored_path,'downloadTokensAbsent':tokens_absent})
   job['recordingChecks']=recording_checks;job['checks'].append({'name':'all_current_staging_recordings_backup_and_restore_exact','passed':bool(recording_checks) and all(x['passed'] for x in recording_checks)})
   job['phase']='verifying_indexes';ref.set(job);return job
  if job['phase']=='verifying_indexes':
   states=[request_json(session,'get','https://firestore.googleapis.com/v1/'+name) for name in job.get('indexOperations',[])]
   if any(not x.get('done') for x in states):return {**job,'indexesPending':True}
   job['checks'].append({'name':'composite_index_configuration_restored','passed':all(not x.get('error') for x in states),'indexes':len(states)})
   # Keep source records and the native backup; remove only the disposable restore database.
   job['phase']='delete_target_started';ref.set(job)
   op=request_json(session,'delete',ROOT+target)
   job.update(phase='deleting_target',operation=op['name']);ref.set(job);return job
  raise RuntimeError('Job requires investigation at phase '+str(job['phase']))
 finally:session.close()

def install(app):
 validate(os.environ);slots=asyncio.Semaphore(1)
 async def admin(request,action):
  from firebase_admin import auth,firestore
  import firebase_admin
  header=request.headers.get('authorization','')
  if not header.startswith('Bearer ') or len(header)>8200:raise HTTPException(401,'Sign in required')
  def work():
   try:fb=firebase_admin.get_app()
   except ValueError:fb=firebase_admin.initialize_app(options={'projectId':PROJECT,'storageBucket':BUCKET})
   if fb.project_id!=PROJECT:raise HTTPException(503,'Wrong staging configuration')
   try:claims=auth.verify_id_token(header[7:],app=fb,check_revoked=True)
   except Exception:raise HTTPException(401,'Sign in required') from None
   profile=firestore.client(app=fb).collection('users').document(claims['uid']).get(field_paths=['role'],timeout=15).to_dict() or {}
   if profile.get('role')!='admin':raise HTTPException(403,'Assessment administrator required')
   return action(fb)
  if slots.locked():raise HTTPException(503,'Assessment already running')
  async with slots:return await asyncio.to_thread(work)
 @app.get('/_assessment/managed/access')
 async def access(request:Request):
  from readiness_review_20261229 import probe_access
  return await admin(request,probe_access)
 @app.post('/_assessment/managed/start')
 async def begin(request:Request):return await admin(request,start)
 @app.post('/_assessment/managed/{job_id}/advance')
 async def progress(job_id:str,request:Request):return await admin(request,lambda fb:advance(fb,job_id))
