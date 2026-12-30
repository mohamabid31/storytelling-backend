"""Temporary staging-only Stripe assessment; no production resource support."""
import asyncio,os
from fastapi import HTTPException,Request
PROJECT='ysw-january-staging';ACCOUNT='acct_1S1DvHQW9Vpd9ojP'
PERMISSIONS=['cloudfunctions.functions.get','cloudfunctions.functions.list','cloudfunctions.functions.update','cloudfunctions.functions.sourceCodeGet','cloudfunctions.functions.sourceCodeSet','secretmanager.secrets.create','secretmanager.secrets.get','secretmanager.versions.add','secretmanager.versions.access','secretmanager.secrets.setIamPolicy','iam.serviceAccounts.actAs']
def validate(env):
 if env.get('YSW_ENV')!='staging' or env.get('FIREBASE_PROJECT_ID')!=PROJECT or env.get('FIREBASE_STORAGE_BUCKET')!=PROJECT+'.firebasestorage.app':raise RuntimeError('Exact isolated staging configuration required')
 if env.get('FIRESTORE_EMULATOR_HOST') or env.get('FIREBASE_AUTH_EMULATOR_HOST'):raise RuntimeError('Managed staging required')
def preflight(fb):
 from google.auth.transport.requests import AuthorizedSession
 import requests
 credential=fb.credential.get_credential()
 if fb.project_id!=PROJECT or getattr(credential,'project_id',None)!=PROJECT:raise RuntimeError('Staging credential required')
 session=AuthorizedSession(credential)
 try:
  q=session.post('https://cloudresourcemanager.googleapis.com/v1/projects/'+PROJECT+':testIamPermissions',json={'permissions':PERMISSIONS},timeout=20)
  allowed=set(q.json().get('permissions',[])) if q.status_code==200 else set()
  result={'project':PROJECT,'serviceAccount':getattr(credential,'service_account_email',None),'permissionStatus':q.status_code,'permissions':{p:p in allowed for p in PERMISSIONS},'stripeKeyConfigured':False,'readOnly':True}
  key=os.getenv('YSW_STAGING_STRIPE_TEST_KEY','')
  if key:
   if not key.startswith('sk_test_') or key.startswith('sk_test_staging_no_remote'):return {**result,'stripeKeyRejected':'Only a genuine Stripe test-mode key is permitted'}
   result['stripeKeyConfigured']=True
   q=requests.get('https://api.stripe.com/v1/account',headers={'Authorization':'Bearer '+key,'Stripe-Version':'2024-06-20'},timeout=20)
   result['stripeAccountStatus']=q.status_code
   if q.status_code==200:result['stripeAccountId']=q.json().get('id');result['expectedSandboxAccount']=q.json().get('id')==ACCOUNT
   q=requests.get('https://api.stripe.com/v1/balance',headers={'Authorization':'Bearer '+key,'Stripe-Version':'2024-06-20'},timeout=20)
   result['stripeBalanceStatus']=q.status_code
   if q.status_code==200:result['stripeLivemode']=q.json().get('livemode')
  return result
 finally:session.close()
def install(app):
 validate(os.environ);slots=asyncio.Semaphore(1)
 async def admin(request,action):
  import firebase_admin
  from firebase_admin import auth,firestore
  header=request.headers.get('authorization','')
  if not header.startswith('Bearer ') or len(header)>8200:raise HTTPException(401,'Sign in required')
  def work():
   try:fb=firebase_admin.get_app()
   except ValueError:fb=firebase_admin.initialize_app(options={'projectId':PROJECT,'storageBucket':PROJECT+'.firebasestorage.app'})
   if fb.project_id!=PROJECT:raise HTTPException(503,'Wrong staging project')
   try:claims=auth.verify_id_token(header[7:],app=fb,check_revoked=True)
   except Exception:raise HTTPException(401,'Sign in required') from None
   data=firestore.client(app=fb).collection('users').document(claims['uid']).get(field_paths=['role'],timeout=15).to_dict() or {}
   if data.get('role')!='admin':raise HTTPException(403,'Assessment administrator required')
   return action(fb)
  if slots.locked():raise HTTPException(503,'Assessment already running')
  async with slots:return await asyncio.to_thread(work)
 @app.get('/_assessment/stripe/preflight')
 async def check(request:Request):return await admin(request,preflight)

 @app.get('/_assessment/stripe/catalogue')
 async def catalogue(request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'catalogue'))
 @app.get('/_assessment/stripe/functions/{name}')
 async def inspect(name:str,request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'inspect',name))

 @app.post('/_assessment/stripe/configure')
 async def configure(request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'configure'))
 @app.post('/_assessment/stripe/functions/{name}/deploy')
 async def deploy(name:str,request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'deploy',name))
 @app.get('/_assessment/stripe/functions/{name}/poll')
 async def poll(name:str,request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'poll',name))

 @app.post('/_assessment/stripe/scenario')
 async def scenario(request:Request):
  body=await request.json()
  if not isinstance(body,dict) or set(body)-{'uid','case','action'} or len(str(body))>1000:raise HTTPException(422,'Fixed test scenario required')
  from readiness_stripe_scenarios import run
  return await admin(request,lambda fb:run(fb,body))

 @app.post('/_assessment/stripe/functions/{name}/renewal-fix')
 async def renewal_fix(name:str,request:Request):
  from readiness_stripe_operations import run
  return await admin(request,lambda fb:run(fb,'renewal-fix',name))
