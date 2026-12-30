"""Temporary read-only managed staging Auth recovery audit. Never production."""
import asyncio,os
from fastapi import Request,HTTPException
from request_security import security
def run():
 from firebase_admin import auth
 from google.auth.transport.requests import AuthorizedSession
 app=security.identity.app;project='ysw-january-staging'
 if app.project_id!=project or os.getenv('YSW_ENV')!='staging':raise RuntimeError('Staging required')
 permissions=['firebaseauth.configs.get','firebaseauth.configs.getHashConfig','firebaseauth.users.get','firebaseauth.users.create','firebaseauth.users.update','firebaseauth.users.delete']
 with AuthorizedSession(app.credential.get_credential()) as session:
  q=session.post('https://cloudresourcemanager.googleapis.com/v1/projects/'+project+':testIamPermissions',json={'permissions':permissions},timeout=30)
  granted=q.json().get('permissions',[]) if q.status_code==200 else []
  c=session.get('https://identitytoolkit.googleapis.com/admin/v2/projects/'+project+'/config',timeout=30)
  config=c.json() if c.status_code==200 else {}
 count=hashed=disabled=claims=0;providers={};nonSynthetic=0
 for user in auth.list_users(max_results=1000,app=app).iterate_all():
  count+=1;hashed+=bool(user.password_hash);disabled+=user.disabled;claims+=bool(user.custom_claims)
  if user.email and not user.email.endswith(('@example.invalid','@example.test','@example.com')):nonSynthetic+=1
  for p in user.provider_data:providers[p.provider_id]=providers.get(p.provider_id,0)+1
 hc=config.get('signIn',{}).get('hashConfig',{}) or config.get('hashConfig',{})
 return {'scope':'Read-only Auth directory census/configuration/IAM audit in staging; no accounts altered, no hashes or secrets returned','serviceAccount':getattr(app.credential.get_credential(),'service_account_email','unknown'),'project':project,'iamStatus':q.status_code,'grantedPermissions':granted,'configStatus':c.status_code,'hashConfigAvailable':bool(hc),'users':count,'usersWithExportedPasswordHash':hashed,'disabledUsers':disabled,'usersWithCustomClaims':claims,'providerCounts':providers,'nonSyntheticEmailCount':nonSynthetic,'passwordRecoveryPrerequisitesPresent':'firebaseauth.configs.getHashConfig' in granted and bool(hc) and hashed>0}
def install(app):
 if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!='ysw-january-staging':raise RuntimeError('Staging required')
 @app.post('/_readiness/recovery-audit')
 async def audit(request:Request):
  p,_=await security.principal(request)
  if p.role!='admin':raise HTTPException(403,'Assessment administrator required')
  return await asyncio.to_thread(run)
