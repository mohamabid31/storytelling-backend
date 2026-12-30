"""Temporary fixed-scope sandbox assessment. Never accepts arbitrary URLs or code."""
import base64,hashlib,io,json,os,zipfile
from urllib.parse import urlparse
from fastapi import HTTPException
PROJECT='ysw-january-staging'
PARENT='projects/'+PROJECT+'/locations/us-central1'
API='https://cloudfunctions.googleapis.com/v2/'
ACCOUNT='acct_1S1DvHQW9Vpd9ojP'
TARGETS=('createCheckoutSession','createCheckoutSessionHttp','createSubscriptionCheckoutSessionHttp','stripeWebhook','createPortalSession','createPortalSessionHttp','refreshSubscriptionDates','refreshSubscriptionDatesHttp','changeSubscriptionPlan','changeSubscriptionPlanHttp','createAddonCheckoutSessionHttp','createOrgPortalSession')
ENTRY_SHA='767d22416059b977f988d336c953dd7bbb2bd8667c75823748105b4d60891d92'
WEBHOOK_URL='https://us-central1-ysw-january-staging.cloudfunctions.net/stripeWebhook'
SECRET_KEY='YSW_READINESS_STRIPE_TEST_KEY'
SECRET_WEBHOOK='YSW_READINESS_STRIPE_WEBHOOK'
EVENTS=['checkout.session.completed','checkout.session.async_payment_succeeded','invoice.payment_failed','invoice.paid','invoice.payment_succeeded','customer.subscription.updated','customer.subscription.deleted']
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
  if i.filename.startswith('/') or '..' in i.filename.split('/') or '\\' in i.filename:raise HTTPException(409,'Unsafe source entry')
  if any(x.startswith('.env') for x in i.filename.split('/')) or 'node_modules' in i.filename.split('/'):continue
  files[i.filename]=z.read(i)
 return meta,files,digest(r.content)
def summary(m,f,h):
 return {'name':m['name'],'state':m.get('state'),'updated':m.get('updateTime'),'archiveSha256':h,'fileHashes':{k:digest(v) for k,v in f.items()},'source':m.get('buildConfig',{}).get('source'),'build':m.get('buildConfig',{}).get('build'),'secretBindings':m.get('serviceConfig',{}).get('secretEnvironmentVariables',[]),'limits':{k:m.get('serviceConfig',{}).get(k) for k in ['availableMemory','maxInstanceCount','maxInstanceRequestConcurrency','serviceAccountEmail']}}
def put_secret(session,name,value,member):
 root='https://secretmanager.googleapis.com/v1/projects/'+PROJECT
 url=root+'/secrets/'+name
 r=session.get(url,timeout=20)
 if r.status_code==404:checked(session.post(root+'/secrets',params={'secretId':name},json={'replication':{'automatic':{}},'labels':{'purpose':'ysw-readiness-test'}},timeout=20))
 else:checked(r)
 version=checked(session.post(url+':addVersion',json={'payload':{'data':base64.b64encode(value.encode()).decode()}},timeout=20))['name'].rsplit('/',1)[-1]
 policy=checked(session.get(url+':getIamPolicy',timeout=20));bindings=policy.setdefault('bindings',[])
 binding=next((b for b in bindings if b['role']=='roles/secretmanager.secretAccessor' and not b.get('condition')),None)
 if binding is None:binding={'role':'roles/secretmanager.secretAccessor','members':[]};bindings.append(binding)
 if member not in binding['members']:binding['members'].append(member);checked(session.post(url+':setIamPolicy',json={'policy':policy},timeout=20))
 return version
def config_ref(fb):
 from firebase_admin import firestore
 return firestore.client(app=fb).collection('readiness_assessment').document('stripe_sandbox')
def configure(fb,session):
 verify();ref=config_ref(fb);previous=ref.get().to_dict() or {}
 if previous.get('configured'):return {k:previous.get(k) for k in ['configured','account','webhookId','keyVersion','webhookVersion','addonPriceMap']}
 meta,_,_=source(session,'stripeWebhook');member='serviceAccount:'+meta['serviceConfig']['serviceAccountEmail']
 endpoints=stripe('GET','webhook_endpoints?limit=100')['data']
 existing=[x for x in endpoints if x.get('url')==WEBHOOK_URL]
 if existing:raise HTTPException(409,'Staging webhook already exists; recover its saved secret rather than replacing it')
 event_data={'url':WEBHOOK_URL,'api_version':'2024-06-20','description':'YSW readiness staging only','metadata[purpose]':'ysw-readiness-isolated'}
 event_data.update({'enabled_events['+str(i)+']':x for i,x in enumerate(EVENTS)})
 webhook=stripe('POST','webhook_endpoints',event_data)
 if webhook.get('livemode') is not False or not webhook.get('secret','').startswith('whsec_'):raise HTTPException(409,'Expected test-only signing secret')
 keyversion=put_secret(session,SECRET_KEY,os.environ['YSW_STAGING_STRIPE_TEST_KEY'],member)
 webhookversion=put_secret(session,SECRET_WEBHOOK,webhook['secret'],member)
 prices=stripe('GET','prices?limit=100&expand[]=data.product')['data'];addons={}
 for p in prices:
  if p.get('livemode') is False and p.get('active') and p.get('recurring') is None:
   n=p.get('product',{}).get('name','').lower()
   if n=='extra pack - 20':addons[p['id']]='extra20'
   if n=='extra pack - 100':addons[p['id']]='extra100'
 if len(addons)!=2:raise HTTPException(409,'Expected two explicit sandbox add-on prices')
 data={'configured':True,'account':ACCOUNT,'webhookId':webhook['id'],'keyVersion':keyversion,'webhookVersion':webhookversion,'addonPriceMap':addons}
 ref.set(data,merge=True);return data
def deploy(fb,session,name):
 from pathlib import Path
 import requests
 cfg=config_ref(fb).get().to_dict() or {}
 if not cfg.get('configured'):raise HTTPException(409,'Configure sandbox first')
 meta,files,h=source(session,name)
 for file,want in {'staging-entry.cjs':'210c36b860cc184aeef923560930c33d899fc74cdcf244ee42390112871ad928','package.json':'2e978c632197aec4cbd105b8cb58fae45ce001dac68ce42affcaa6dfb65a155c','stripe.js':'014cc11eb7b47f1f473c7686d286087451f271294225cb1002c83ade87811958'}.items():
  if digest(files.get(file,b''))!=want:raise HTTPException(409,'Current billing baseline mismatch: '+file)
 entry=Path(__file__).with_name('readiness_stripe_entry.cjs').read_bytes()
 if digest(entry)!=ENTRY_SHA:raise HTTPException(409,'Reviewed test adapter mismatch')
 before=summary(meta,files,h);config_ref(fb).collection('functions').document(name).set({'before':meta,'hashes':before['fileHashes']})
 files['staging-entry.cjs']=entry;out=io.BytesIO()
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for k,v in sorted(files.items()):z.writestr(k,v)
 upload=checked(session.post(API+PARENT+'/functions:generateUploadUrl',json={'environment':'GEN_2'},timeout=25));url=upload['uploadUrl']
 if urlparse(url).scheme!='https' or urlparse(url).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected upload host')
 q=requests.put(url,data=out.getvalue(),headers={'Content-Type':'application/zip'},timeout=40);q.raise_for_status()
 env=dict(meta.get('serviceConfig',{}).get('environmentVariables',{}));env.update(YSW_STAGING_STRIPE_TEST_MODE='true',YSW_STAGING_STRIPE_ACCOUNT_ID=ACCOUNT,YSW_ADDON_PRICE_MAP=json.dumps(cfg['addonPriceMap']))
 secrets=[x for x in meta.get('serviceConfig',{}).get('secretEnvironmentVariables',[]) if x['key'] not in ['STRIPE_SECRET_KEY','STRIPE_WEBHOOK_SECRET']]
 secrets.append({'key':'STRIPE_SECRET_KEY','projectId':PROJECT,'secret':SECRET_KEY,'version':cfg['keyVersion']})
 if name=='stripeWebhook':secrets.append({'key':'STRIPE_WEBHOOK_SECRET','projectId':PROJECT,'secret':SECRET_WEBHOOK,'version':cfg['webhookVersion']})
 op=checked(session.patch(API+meta['name'],params={'updateMask':'buildConfig.source,serviceConfig.environmentVariables,serviceConfig.secretEnvironmentVariables'},json={'name':meta['name'],'buildConfig':{'source':{'storageSource':upload['storageSource']}},'serviceConfig':{'environmentVariables':env,'secretEnvironmentVariables':secrets}},timeout=40))
 config_ref(fb).collection('functions').document(name).set({'operation':op['name'],'candidateEntrySha':ENTRY_SHA},merge=True)
 return {'before':before,'operation':op['name'],'done':op.get('done',False),'candidateEntrySha':ENTRY_SHA}
def run(fb,action,name=None):
 from google.auth.transport.requests import AuthorizedSession
 if fb.project_id!=PROJECT or fb.credential.get_credential().project_id!=PROJECT:raise HTTPException(503,'Staging required')
 if action=='catalogue':
  verify();data=stripe('GET','prices?limit=100&expand[]=data.product')
  return {'account':ACCOUNT,'hasMore':data.get('has_more'),'prices':[{'id':p['id'],'active':p.get('active'),'livemode':p.get('livemode'),'amount':p.get('unit_amount'),'currency':p.get('currency'),'recurring':p.get('recurring'),'lookupKey':p.get('lookup_key'),'metadata':p.get('metadata'),'product':{k:p['product'].get(k) for k in ['id','name','active','metadata']}} for p in data['data']]}
 with AuthorizedSession(fb.credential.get_credential()) as session:
  if action=='inspect':
   m,f,h=source(session,name);return summary(m,f,h)
  if action=='renewal-fix':return apply_renewal_fix(fb,session,name)
  if action=='configure':return configure(fb,session)
  if action=='deploy':return deploy(fb,session,name)
  if action=='poll':
   if name not in TARGETS:raise HTTPException(422,'Billing target required')
   saved=config_ref(fb).collection('functions').document(name).get().to_dict() or {};opname=saved.get('operation','')
   if not opname.startswith(PARENT+'/operations/'):raise HTTPException(409,'No recorded staging operation')
   op=checked(session.get(API+opname,timeout=25));return {'name':opname,'done':op.get('done',False),'error':op.get('error'),'state':op.get('response',{}).get('state')}
  raise HTTPException(422,'Unknown fixed assessment action')

def apply_renewal_fix(fb,session,name):
 from pathlib import Path
 import requests
 if name not in {'stripeWebhook','refreshSubscriptionDates','createPortalSession'}:raise HTTPException(422,'Only existing renewal writers are accepted')
 m,files,h=source(session,name)
 if digest(files.get('staging-entry.cjs',b''))!=ENTRY_SHA or digest(files.get('stripe.js',b'')) not in {'014cc11eb7b47f1f473c7686d286087451f271294225cb1002c83ade87811958','98ea0dbbf496a10927db2dc61337657a3e96e274a530c6c0875f4d240173bf51','5c911695233500ea40d33f05967d25c1b906310a35ee399d223b85b774ca5cd5','46fe84efa64e2fa3b7fe77a7a66aafe6969c5ad2abe068678159c60d848b4e76'}:raise HTTPException(409,'Reviewed deployed billing baseline required')
 for dest,(filename,want) in RENEWAL_FILES.items():
  value=Path(__file__).with_name(filename).read_bytes()
  if digest(value)!=want:raise HTTPException(409,'Fixed renewal patch hash mismatch')
  files[dest]=value
 out=io.BytesIO()
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for k,v in sorted(files.items()):z.writestr(k,v)
 upload=checked(session.post(API+PARENT+'/functions:generateUploadUrl',json={'environment':'GEN_2'},timeout=25));url=upload['uploadUrl']
 if urlparse(url).hostname!='storage.googleapis.com' or urlparse(url).scheme!='https':raise HTTPException(502,'Unexpected upload host')
 q=requests.put(url,data=out.getvalue(),headers={'Content-Type':'application/zip'},timeout=40);q.raise_for_status()
 op=checked(session.patch(API+m['name'],params={'updateMask':'buildConfig.source'},json={'name':m['name'],'buildConfig':{'source':{'storageSource':upload['storageSource']}}},timeout=40))
 config_ref(fb).collection('functions').document(name).set({'renewalFixBeforeSource':m['buildConfig']['source'],'operation':op['name'],'renewalFixHashes':{k:v[1] for k,v in RENEWAL_FILES.items()}},merge=True)
 return {'name':name,'operation':op['name'],'done':op.get('done',False),'patchHashes':{k:v[1] for k,v in RENEWAL_FILES.items()}}

RENEWAL_FILES={'stripe.js': ['readiness_billing_stripe.js', '9864a5be62c8d63ac4619198c342d247370f8619f87da84d7ff8b5666c3da5a1'], 'school-subscription-target.js': ['readiness_billing_school_target.js', '80b3d04e93f46257f44b67021ce6f233a9b884914704ca60a796173c03551e4b'], 'funded-subscription.js': ['readiness_billing_funded.js', 'de57f3c4b152fa0029bd78f520819cec2a29164a83c4115f98b50f8780544db0']}
