"""Fixed-target, temporary staging assessment configuration. Never production."""
import os,io,json,zipfile,hashlib,asyncio
from pathlib import Path
from urllib.parse import urlparse
from fastapi import Request,HTTPException
from request_security import security
PROJECT='ysw-january-staging';ROOT='projects/'+PROJECT+'/locations/us-central1';NAME=ROOT+'/functions/whoAmIHttp';API='https://cloudfunctions.googleapis.com/v2/'
def checked(r):
 if not r.ok:
  try:msg=r.json().get('error',{}).get('message','')
  except Exception:msg=''
  raise HTTPException(502,{'upstreamStatus':r.status_code,'message':msg[:350]})
 return r.json()
def run(action):
 import requests
 from google.auth.transport.requests import AuthorizedSession
 from firebase_admin import firestore
 fb=security.identity.app
 if fb.project_id!=PROJECT or os.getenv('YSW_ENV')!='staging':raise HTTPException(503,'Staging required')
 db=firestore.client(app=fb);ref=db.document('readiness_assessment/independent_probe_v22')
 with AuthorizedSession(fb.credential.get_credential()) as s:
  m=checked(s.get(API+NAME,timeout=30))
  if action=='poll':
   d=ref.get().to_dict() or {};name=d.get('operation','')
   if not name.startswith(ROOT+'/operations/'):return {'state':m.get('state'),'operation':None}
   op=checked(s.get(API+name,timeout=30));return {'done':op.get('done',False),'error':op.get('error'),'functionState':m.get('state'),'uri':m.get('serviceConfig',{}).get('uri')}
  if action=='verify':
   d=ref.get().to_dict() or {};before=d.get('before',{});expected=d.get('beforeHashes',{})
   u=checked(s.post(API+NAME+':generateDownloadUrl',json={},timeout=30))['downloadUrl']
   if urlparse(u).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected source host')
   q=requests.get(u,timeout=40);q.raise_for_status();archive=zipfile.ZipFile(io.BytesIO(q.content));actual={i.filename:hashlib.sha256(archive.read(i)).hexdigest() for i in archive.infolist() if not i.is_dir() and not i.filename.startswith('.env') and 'node_modules' not in i.filename.split('/')}
   limits=['availableMemory','availableCpu','timeoutSeconds','maxInstanceRequestConcurrency','maxInstanceCount','serviceAccountEmail','secretEnvironmentVariables']
   return {'state':m.get('state'),'sourceRestored':actual==expected,'configurationRestored':all(m.get('serviceConfig',{}).get(k)==before.get('serviceConfig',{}).get(k) for k in limits),'originalFileCount':len(expected),'currentFileCount':len(actual),'probeModuleAbsent':'independent_probe.cjs' not in actual,'build':m.get('buildConfig',{}).get('build')}
  if action=='inspect':
   return {'name':m['name'],'state':m.get('state'),'entryPoint':m['buildConfig'].get('entryPoint'),'runtime':m['buildConfig'].get('runtime'),'limits':{k:m['serviceConfig'].get(k) for k in ['availableMemory','availableCpu','timeoutSeconds','maxInstanceRequestConcurrency','maxInstanceCount']},'build':m['buildConfig'].get('build')}
  saved=ref.get().to_dict() or {}
  if action=='deploy' and saved.get('deployed'):raise HTTPException(409,'Probe already deployed; poll or restore')
  if action=='restore':
   before=saved.get('before')
   if not before:raise HTTPException(409,'No captured staging baseline')
   limits={k:before['serviceConfig'][k] for k in ['availableMemory','timeoutSeconds','maxInstanceRequestConcurrency']}
   limits['availableCpu']=before['serviceConfig'].get('availableCpu','1')
   u=checked(s.post(API+NAME+':generateDownloadUrl',json={},timeout=30))['downloadUrl']
   if urlparse(u).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected source host')
   q=requests.get(u,timeout=40);q.raise_for_status()
   z=zipfile.ZipFile(io.BytesIO(q.content));files={i.filename:z.read(i) for i in z.infolist() if not i.is_dir()}
   files.pop('independent_probe.cjs',None)
   entry=json.loads(files['package.json']).get('main','index.js')
   suffix=b"\nmodule.exports.whoAmIHttp = require('./independent_probe.cjs')(module.exports.whoAmIHttp);\n"
   if files[entry].endswith(suffix):files[entry]=files[entry][:-len(suffix)]
   original={k:hashlib.sha256(v).hexdigest() for k,v in files.items() if not k.startswith('.env') and 'node_modules' not in k.split('/')}
   if original!=saved['beforeHashes']:raise HTTPException(409,'Original source archive no longer matches baseline')
   restored=io.BytesIO()
   with zipfile.ZipFile(restored,'w',zipfile.ZIP_DEFLATED) as archive:
    for k,v in files.items():archive.writestr(k,v)
   upload=checked(s.post(API+ROOT+'/functions:generateUploadUrl',json={'environment':'GEN_2'},timeout=30))
   if urlparse(upload['uploadUrl']).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected upload host')
   put=requests.put(upload['uploadUrl'],data=restored.getvalue(),headers={'Content-Type':'application/zip'},timeout=40);put.raise_for_status()
   before['buildConfig']['source']={'storageSource':upload['storageSource']}
   op=checked(s.patch(API+NAME,params={'updateMask':'buildConfig.source,serviceConfig.availableMemory,serviceConfig.availableCpu,serviceConfig.timeoutSeconds,serviceConfig.maxInstanceRequestConcurrency'},json={'name':NAME,'buildConfig':{'source':before['buildConfig']['source']},'serviceConfig':limits},timeout=40));ref.set({'operation':op['name'],'restoring':True},merge=True);return {'operation':op['name']}
  if action not in {'deploy','update'}:raise HTTPException(422,'Unknown fixed action')
  if m.get('environment')!='GEN_2' or m['buildConfig'].get('entryPoint')!='whoAmIHttp' or m['buildConfig'].get('runtime')!='nodejs22':raise HTTPException(409,'Unexpected staging function')
  u=checked(s.post(API+NAME+':generateDownloadUrl',json={},timeout=30))['downloadUrl']
  if urlparse(u).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected source host')
  r=requests.get(u,timeout=40);r.raise_for_status();z=zipfile.ZipFile(io.BytesIO(r.content));files={}
  if sum(i.file_size for i in z.infolist())>15_000_000:raise HTTPException(409,'Source too large')
  for i in z.infolist():
   if i.is_dir():continue
   if '..' in i.filename.split('/') or i.filename.startswith('/') or '\\' in i.filename:raise HTTPException(409,'Unsafe source path')
   if 'node_modules' in i.filename.split('/') or any(p.startswith('.env') for p in i.filename.split('/')):continue
   files[i.filename]=z.read(i)
  entry=json.loads(files['package.json']).get('main','index.js')
  if entry not in files or (action=='deploy' and 'independent_probe.cjs' in files) or (action=='update' and 'independent_probe.cjs' not in files):raise HTTPException(409,'Unexpected probe source')
  hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
  if action=='deploy':ref.set({'before':m,'beforeHashes':hashes,'deployed':False})
  files['independent_probe.cjs']=Path(__file__).with_name('independent_probe.cjs').read_bytes()
  if action=='deploy':files[entry]+=b"\nmodule.exports.whoAmIHttp = require('./independent_probe.cjs')(module.exports.whoAmIHttp);\n"
  out=io.BytesIO()
  with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
   for k,v in sorted(files.items()):z.writestr(k,v)
  upload=checked(s.post(API+ROOT+'/functions:generateUploadUrl',json={'environment':'GEN_2'},timeout=30));u=upload['uploadUrl']
  if urlparse(u).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected upload host')
  q=requests.put(u,data=out.getvalue(),headers={'Content-Type':'application/zip'},timeout=40);q.raise_for_status()
  op=checked(s.patch(API+NAME,params={'updateMask':'buildConfig.source,serviceConfig.availableMemory,serviceConfig.availableCpu,serviceConfig.timeoutSeconds,serviceConfig.maxInstanceRequestConcurrency'},json={'name':NAME,'buildConfig':{'source':{'storageSource':upload['storageSource']}},'serviceConfig':{'availableMemory':'512Mi','availableCpu':'1','timeoutSeconds':540,'maxInstanceRequestConcurrency':1}},timeout=40));ref.set({'operation':op['name'],'deployed':True,'probeHash':hashlib.sha256(files['independent_probe.cjs']).hexdigest()},merge=True);return {'operation':op['name'],'baselineFiles':len(hashes),'probeHash':hashlib.sha256(files['independent_probe.cjs']).hexdigest()}
def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!=PROJECT:raise RuntimeError('Staging only')
 lock=asyncio.Lock()
 @app.post('/_readiness/independent/{action}')
 async def manage(action:str,request:Request):
  if action not in {'inspect','deploy','update','poll','restore','verify'}:raise HTTPException(404,'Not found')
  p,_=await security.principal(request)
  if p.role!='admin':raise HTTPException(403,'Assessment administrator required')
  if lock.locked():raise HTTPException(409,'Assessment operation in progress')
  async with lock:return await asyncio.to_thread(run,action)
