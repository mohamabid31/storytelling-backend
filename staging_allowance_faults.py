"""Response-loss simulation only in the guarded isolated staging entry."""
import re
import httpx
from staging_diagnostics import validate_stage
validate_stage()
_original=httpx.AsyncClient.post
_losses={}
async def post(self,url,*args,**kwargs):
 response=await _original(self,url,*args,**kwargs)
 if str(url) not in ['https://us-central1-ysw-january-staging.cloudfunctions.net/consumeStorySchool','https://us-central1-ysw-january-staging.cloudfunctions.net/consumeStoryHttp']:return response
 data=kwargs.get('json') or {};data=data.get('data',data);key=data.get('requestId','');action=data.get('action')
 m=re.fullmatch(r'synthetic-loss-(once|twice)-(reserve|commit|release)-[0-9]+',key)
 if m and m[2]==action and response.status_code==200:
  identity=(key,action);count=_losses.get(identity,0);limit=1 if m[1]=='once' else 2
  if count<limit:
   if len(_losses)>=128:_losses.clear()
   _losses[identity]=count+1
   raise httpx.ReadError('Synthetic loss after managed allowance action',request=response.request)
 return response
httpx.AsyncClient.post=post
