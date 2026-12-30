"""Temporary fixed-purpose synthetic recording test. Staging only."""
import asyncio,hashlib,io,os,secrets,time,wave
from fastapi import Request,HTTPException
from pydantic import BaseModel,Field
from request_security import security
class Drill(BaseModel):
 ownerUid:str=Field(min_length=1,max_length=128,pattern=r'^[A-Za-z0-9_-]+$')
def run(owner):
 from firebase_admin import storage,firestore
 import requests
 from urllib.parse import quote
 app=security.identity.app
 if app.project_id!='ysw-january-staging' or os.getenv('YSW_ENV')!='staging':raise RuntimeError('Staging only')
 db=firestore.client(app=app);student=db.document('students/'+owner).get().to_dict() or {}
 # The load fixture has a synthetic email identity, and all schools have managed fixture names.
 from firebase_admin import auth
 user=auth.get_user(owner,app=app)
 if not user.email or not user.email.endswith('@example.invalid') or not student.get('schoolId'):raise HTTPException(409,'Synthetic managed pupil required')
 school=db.document('schools/'+student['schoolId']).get().to_dict() or {}
 name=str(school.get('name') or school.get('schoolName') or '')
 if not any(x in name.lower() for x in ['synthetic','readiness','fixture','load']):raise HTTPException(409,'Synthetic managed school required')
 bucket=storage.bucket(app=app)
 if bucket.name!='ysw-january-staging.firebasestorage.app':raise RuntimeError('Wrong staging bucket')
 stream=io.BytesIO()
 with wave.open(stream,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(bytes(1600))
 data=stream.getvalue();token=secrets.token_hex(24);path='recordings/'+owner+'/v23-server-token-drill-'+str(time.time_ns())+'.wav';blob=bucket.blob(path)
 blob.metadata={'firebaseStorageDownloadTokens':token,'readinessPurpose':'v23-synthetic-token-drill'}
 blob.upload_from_string(data,content_type='audio/wav',if_generation_match=0,timeout=15)
 blob.reload(timeout=15)
 url='https://firebasestorage.googleapis.com/v0/b/'+bucket.name+'/o/'+quote(path,safe='')+'?alt=media&token='+token
 before=requests.get(url,timeout=15);generation=blob.generation;metageneration=blob.metageneration
 metadata=dict(blob.metadata or {});metadata.pop('firebaseStorageDownloadTokens',None);blob.metadata=metadata
 blob.patch(if_generation_match=generation,if_metageneration_match=metageneration,timeout=15)
 after=requests.get(url,timeout=15);blob.reload(timeout=15);saved=blob.download_as_bytes(if_generation_match=generation,timeout=15)
 checks=[{'check':'legacy public token works before revocation','status':before.status_code,'passed':before.status_code==200 and before.content==data},{'check':'legacy token denied after privileged conditional revocation','status':after.status_code,'passed':after.status_code in {401,403,404}},{'check':'same object generation and bytes preserved','passed':blob.generation==generation and saved==data},{'check':'unrelated metadata preserved and token removed','passed':blob.metadata.get('readinessPurpose')=='v23-synthetic-token-drill' and not blob.metadata.get('firebaseStorageDownloadTokens')}]
 return {'scope':'One new synthetic staging object only; no existing recording, account, Firestore or production writes','path':path,'checks':checks,'passed':all(x['passed'] for x in checks),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!='ysw-january-staging':raise RuntimeError('Staging required')
 lock=asyncio.Lock()
 @app.post('/_readiness/recording-drill')
 async def drill(body:Drill,request:Request):
  principal,_=await security.principal(request)
  if principal.role!='admin':raise HTTPException(403,'Assessment administrator required')
  if lock.locked():raise HTTPException(409,'Drill running')
  async with lock:return await asyncio.to_thread(run,body.ownerUid)
