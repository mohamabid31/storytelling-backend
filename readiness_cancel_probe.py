"""Temporary explicit failure simulation; isolated staging only."""
import os,asyncio,secrets
from types import SimpleNamespace
from datetime import timedelta
from fastapi import Request,HTTPException
from request_security import security,RequestSecurity,ExistingAllowances,now
PAYLOAD={'genre':'Adventure','length':'Short','ageGroup':'6-9 years old','storyDescription':'Synthetic cancellation recovery'}
def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!='ysw-january-staging':raise RuntimeError('Isolated staging only')
 @app.post('/_readiness/cancel')
 async def simulate(request:Request):
  admin,_=await security.principal(request)
  if admin.role!='admin':raise HTTPException(403,'Assessment administrator required.')
  if len(await request.body())>15000:raise HTTPException(413,'Request too large.')
  body=await request.json();token=body.get('pupilToken','');mode=body.get('mode','cancel')
  if mode not in {'cancel','stale_started','stale_debit','stale_generating'}:raise HTTPException(422,'Unknown simulation.')
  p=await asyncio.to_thread(security.identity.resolve,token)
  if p.role!='student':raise HTTPException(403,'Synthetic pupil required.')
  key='interruption-'+secrets.token_hex(12);original=ExistingAllowances()
  class CancelAfterReserve:
   async def consume(self,p,t,k):
    if mode!='stale_started':await original.consume(p,t,k)
    raise asyncio.CancelledError()
   async def finish(self,*a):return await original.finish(*a)
  isolated=RequestSecurity();isolated._identity=security.identity;isolated._ledger=security.ledger;isolated.quota=CancelAfterReserve()
  async def never_provider(*a):raise RuntimeError('The interruption simulation must not dispatch a provider.')
  try:
   try:await isolated.generate(SimpleNamespace(headers={'idempotency-key':key}),never_provider,p,token,PAYLOAD)
   except asyncio.CancelledError:pass
   if mode!='cancel':
    phase={'stale_started':'started','stale_debit':'debit_started','stale_generating':'generating'}[mode]
    await asyncio.to_thread(security.ledger.ref(p.uid,key).update,{'state':phase,'updatedAt':now()-timedelta(seconds=301)})
   snap=await asyncio.to_thread(security.ledger.ref(p.uid,key).get)
   return {'key':key,'mode':mode,'state':(snap.to_dict() or {}).get('state'),'providerDispatched':False}
  finally:await original.close()
