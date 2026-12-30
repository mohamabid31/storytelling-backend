"""Temporary fixed-scope sandbox assessment. Never accepts arbitrary URLs or code."""
import base64,hashlib,io,json,os,zipfile
from urllib.parse import urlparse
from fastapi import HTTPException
PROJECT='ysw-january-staging'
PARENT='projects/'+PROJECT+'/locations/us-central1'
API='https://cloudfunctions.googleapis.com/v2/'
ACCOUNT='acct_1S1DvHQW9Vpd9ojP'
TARGETS=('createCheckoutSession','createCheckoutSessionHttp','createSubscriptionCheckoutSessionHttp','stripeWebhook','createPortalSession','createPortalSessionHttp','refreshSubscriptionDates','refreshSubscriptionDatesHttp','changeSubscriptionPlan','changeSubscriptionPlanHttp')
def digest(b):return hashlib.sha256(b).hexdigest()
def checked(r):
 if not r.ok:
  try:e=r.json().get('error',{})
  except Exception:e={}
  raise HTTPException(502,{'upstreamStatus':r.status_code,'code':e.get('status') or e.get('code'),'message':str(e.get('message','Upstream request failed'))[:500]})
 return r.json()
def stripe(method,path,data=None):
 import requests
 key=os.getenv('YSW_STAGING_STRIPE_TEST_KEY','')
 if not key.startswith('sk_test_') or key.startswith('sk_test_staging_no_remote'):raise HTTPException(503,'Genuine test key required')
 return checked(requests.request(method,'https://api.stripe.com/v1/'+path,auth=(key,''),data=data,headers={'Stripe-Version':'2024-06-20'},timeout=35))
def verify():
 account=stripe('GET','account');balance=stripe('GET','balance')
 if account.get('id')!=ACCOUNT or balance.get('livemode') is not False:raise HTTPException(409,'Authorised sandbox account required')
def source(session,name):
 import requests
 if name not in TARGETS:raise HTTPException(422,'Billing target required')
 meta=checked(session.get(API+PARENT+'/functions/'+name,timeout=25))
 if meta.get('environment')!='GEN_2' or meta.get('buildConfig',{}).get('entryPoint')!=name or meta.get('buildConfig',{}).get('runtime')!='nodejs22':raise HTTPException(409,'Unexpected deployed configuration')
 url=checked(session.post(API+PARENT+'/functions/'+name+':generateDownloadUrl',json={},timeout=25))['downloadUrl']
 if urlparse(url).hostname!='storage.googleapis.com' or urlparse(url).scheme!='https':raise HTTPException(502,'Unexpected archive host')
 r=requests.get(url,timeout=40);r.raise_for_status()
 if len(r.content)>5_000_000:raise HTTPException(409,'Archive too large')
 z=zipfile.ZipFile(io.BytesIO(r.content));files={}
 if sum(x.file_size for x in z.infolist())>15_000_000:raise HTTPException(409,'Expanded archive too large')
 for i in z.infolist():
  if i.is_dir():continue
  if i.filename.startswith('/') or '..' in i.filename.split('/') or '\\' in i.filename or i.filename.startswith('.env') or 'node_modules' in i.filename.split('/'):raise HTTPException(409,'Unsafe source entry')
  files[i.filename]=z.read(i)
 return meta,files,digest(r.content)
def summary(m,f,h):
 return {'name':m['name'],'state':m.get('state'),'updated':m.get('updateTime'),'archiveSha256':h,'fileHashes':{k:digest(v) for k,v in f.items()},'source':m.get('buildConfig',{}).get('source'),'build':m.get('buildConfig',{}).get('build'),'secretBindings':m.get('serviceConfig',{}).get('secretEnvironmentVariables',[]),'limits':{k:m.get('serviceConfig',{}).get(k) for k in ['availableMemory','maxInstanceCount','maxInstanceRequestConcurrency','serviceAccountEmail']}}
def run(fb,action,name=None):
 from google.auth.transport.requests import AuthorizedSession
 if fb.project_id!=PROJECT or fb.credential.get_credential().project_id!=PROJECT:raise HTTPException(503,'Staging required')
 if action=='catalogue':
  verify();data=stripe('GET','prices?limit=100&expand[]=data.product')
  return {'account':ACCOUNT,'hasMore':data.get('has_more'),'prices':[{'id':p['id'],'active':p.get('active'),'livemode':p.get('livemode'),'amount':p.get('unit_amount'),'currency':p.get('currency'),'recurring':p.get('recurring'),'lookupKey':p.get('lookup_key'),'metadata':p.get('metadata'),'product':{k:p['product'].get(k) for k in ['id','name','active','metadata']}} for p in data['data']]}
 with AuthorizedSession(fb.credential.get_credential()) as session:
  if action=='inspect':
   m,f,h=source(session,name);return summary(m,f,h)
  raise HTTPException(422,'Unknown fixed assessment action')
