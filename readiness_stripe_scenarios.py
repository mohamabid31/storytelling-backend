"""Fixed synthetic sandbox scenarios. No production, arbitrary price or real email support."""
import time
from fastapi import HTTPException
from readiness_stripe_operations import stripe,verify,config_ref,PROJECT
CASES={'personal_month':('personal','personal',699,'month',50,1),'personal_year':('personal','personal',7130,'year',50,1),'family_lite':('family_lite','family',999,'month',80,3),'family_big':('family_big','family',1599,'month',150,5),'school_month':('school_50','school',29950,'month',40,50),'school_year':('school_50','school',323460,'year',40,50)}
def profile(fb,uid):
 from firebase_admin import auth,firestore
 u=auth.get_user(uid,app=fb)
 if not (u.email or '').startswith('ysw-billing-20261230-') or not u.email.endswith('@example.invalid') or u.user_metadata.creation_timestamp<1798588800000:raise HTTPException(403,'Fresh synthetic billing identity required')
 return firestore.client(app=fb),u

def summary(db,uid,state):
 u=db.document('users/'+uid).get().to_dict() or {};school=db.document('schools/'+uid).get().to_dict() or {}
 keys=['role','orgId','schoolId','plan','subscription','entitlements','usageUsed','usageMonth','extraCreditsRemaining','extraStories','extraCredits','extraStoryCredits','storyBank','addons']
 return {'case':state.get('case'),'customerId':state.get('customerId'),'clockId':state.get('clockId'),'subscriptionId':state.get('subscriptionId'),'user':{k:u[k] for k in keys if k in u},'school':{k:school[k] for k in ['package','subscription','ownerUid'] if k in school}}

def catalogue(fb):
 ref=config_ref(fb);cfg=ref.get().to_dict() or {}
 if cfg.get('scenarioPrices'):return cfg['scenarioPrices']
 verify();prices={}
 for case,(key,kind,amount,interval,cap,seats) in CASES.items():
  meta={'package_key':key,'package_kind':kind,'story_quota_month':str(cap),'recordings_limit':'3','concurrent_users':str(seats),'purpose':'ysw-readiness-isolated'}
  meta['seats_students' if kind=='school' else 'seats_family']=str(seats)
  if kind=='school':meta['per_student_cap']='40'
  p={'name':'YSW readiness '+case};p.update({'metadata['+k+']':v for k,v in meta.items()})
  product=stripe('POST','products',p);price=stripe('POST','prices',{'product':product['id'],'currency':'gbp','unit_amount':str(amount),'recurring[interval]':interval,'metadata[purpose]':'ysw-readiness-isolated'})
  if price.get('livemode') is not False:raise HTTPException(409,'Test catalogue required')
  prices[case]=price['id']
 ref.set({'scenarioPrices':prices},merge=True);return prices

def run(fb,body):
 uid=body.get('uid','');case=body.get('case');action=body.get('action')
 if case not in CASES or action not in {'prepare','subscribe','advance','fail-next','inspect','cancel','events','replay','addon-inspect','replay-addon'}:raise HTTPException(422,'Fixed test case/action required')
 db,user=profile(fb,uid);ref=config_ref(fb).collection('cases').document(uid);saved=ref.get().to_dict() or {}
 if saved and saved.get('case')!=case:raise HTTPException(409,'Fixture case cannot be reassigned')
 if action=='prepare':
  if saved.get('customerId'):return summary(db,uid,saved)
  prices=catalogue(fb);now=int(time.time())
  clock=stripe('POST','test_helpers/test_clocks',{'frozen_time':str(now),'name':'YSW '+case+' staging'})
  customer=stripe('POST','customers',{'email':user.email,'name':'Synthetic YSW readiness '+case,'test_clock':clock['id'],'metadata[purpose]':'ysw-readiness-isolated','metadata[firebaseUid]':uid})
  pm=stripe('POST','payment_methods',{'type':'card','card[token]':'tok_visa'});stripe('POST','payment_methods/'+pm['id']+'/attach',{'customer':customer['id']});stripe('POST','customers/'+customer['id'],{'invoice_settings[default_payment_method]':pm['id']})
  saved={'case':case,'customerId':customer['id'],'clockId':clock['id'],'priceId':prices[case],'initialTime':now,'paymentMethodId':pm['id']};ref.set(saved)
  db.document('users/'+uid).set({'stripeCustomerId':customer['id']},merge=True);db.document('stripe_customers/'+customer['id']).set({'uid':uid,'syntheticReadiness':True})
  return summary(db,uid,saved)
 if not saved.get('customerId'):raise HTTPException(409,'Prepare fixture first')
 if action=='subscribe':
  if not saved.get('subscriptionId'):
   sub=stripe('POST','subscriptions',{'customer':saved['customerId'],'items[0][price]':saved['priceId'],'metadata[uid]':uid,'metadata[purpose]':'ysw-readiness-isolated','payment_behavior':'error_if_incomplete'})
   if sub.get('livemode') is not False:raise HTTPException(409,'Test subscription required')
   saved['subscriptionId']=sub['id'];ref.set(saved)
  sub=stripe('GET','subscriptions/'+saved['subscriptionId']);return {**summary(db,uid,saved),'stripe':{k:sub.get(k) for k in ['id','status','current_period_start','current_period_end','livemode']}}
 if action=='advance':
  sub=stripe('GET','subscriptions/'+saved['subscriptionId']);clock=stripe('GET','test_helpers/test_clocks/'+saved['clockId'])
  if clock['status']!='ready':return {'clockStatus':clock['status'],'waiting':True}
  target=int(sub['current_period_end'])+3600;moved=stripe('POST','test_helpers/test_clocks/'+saved['clockId']+'/advance',{'frozen_time':str(target)});return {'clockStatus':moved['status'],'target':target}
 if action=='fail-next':
  pm=stripe('POST','payment_methods',{'type':'card','card[token]':'tok_chargeCustomerFail'});stripe('POST','payment_methods/'+pm['id']+'/attach',{'customer':saved['customerId']});stripe('POST','customers/'+saved['customerId'],{'invoice_settings[default_payment_method]':pm['id']});return {'failedPaymentMethodConfigured':True}
 if action=='cancel':
  sub=stripe('DELETE','subscriptions/'+saved['subscriptionId']);return {'subscriptionStatus':sub.get('status'),'livemode':sub.get('livemode')}
 if action=='events':
  events=stripe('GET','events?limit=100')['data'];own=[]
  for e in events:
   if e.get('data',{}).get('object',{}).get('customer')==saved['customerId']:
    p=db.document('stripe_events/'+e['id']).get().to_dict() or {};own.append({'id':e['id'],'type':e['type'],'livemode':e.get('livemode'),'pendingWebhooks':e.get('pending_webhooks'),'processed':{k:p.get(k) for k in ['done','type','scope','error','warn'] if k in p}})
  return {'events':own,**summary(db,uid,saved)}
 if action=='inspect':
  result=summary(db,uid,saved);result['clockStatus']=stripe('GET','test_helpers/test_clocks/'+saved['clockId']).get('status')
  if saved.get('subscriptionId'):
   sub=stripe('GET','subscriptions/'+saved['subscriptionId']);result['stripe']={k:sub.get(k) for k in ['id','status','current_period_start','current_period_end','livemode']}
  return result
 if action=='addon-inspect':
  sessions=stripe('GET','checkout/sessions?customer='+saved['customerId']+'&limit=20')['data'];return {'sessions':[{k:s.get(k) for k in ['id','mode','status','payment_status','livemode','amount_total']} for s in sessions],**summary(db,uid,saved)}
 if action in {'replay','replay-addon'}:return replay(fb,db,uid,saved,action)

def replay(fb,db,uid,saved,action):
 import requests,json,hmac,hashlib,base64
 from google.auth.transport.requests import AuthorizedSession
 from readiness_stripe_operations import SECRET_WEBHOOK,WEBHOOK_URL,checked
 events=stripe('GET','events?limit=100')['data'];event=next((e for e in events if e.get('data',{}).get('object',{}).get('customer')==saved['customerId'] and e['type']==('checkout.session.completed' if action=='replay-addon' else 'invoice.paid')),None)
 if action=='replay-addon' and event is None:
  events=stripe('GET','events?type=checkout.session.completed&limit=100')['data'];event=next((e for e in events if e.get('data',{}).get('object',{}).get('customer')==saved['customerId']),None)
 if not event:raise HTTPException(409,'Actual successful invoice event required')
 with AuthorizedSession(fb.credential.get_credential()) as session:
  cfg=config_ref(fb).get().to_dict();secret=checked(session.get('https://secretmanager.googleapis.com/v1/projects/'+PROJECT+'/secrets/'+SECRET_WEBHOOK+'/versions/'+cfg['webhookVersion']+':access',timeout=20));signing=base64.b64decode(secret['payload']['data']).decode()
 payload=json.dumps(event,separators=(',',':')).encode();now=str(int(time.time()));sig=hmac.new(signing.encode(),now.encode()+b'.'+payload,hashlib.sha256).hexdigest()
 q=requests.post(WEBHOOK_URL,data=payload,headers={'Content-Type':'application/json','Stripe-Signature':'t='+now+',v1='+sig},timeout=35)
 return {'eventId':event['id'],'type':event['type'],'status':q.status_code,'response':q.text[:100],**summary(db,uid,saved)}
