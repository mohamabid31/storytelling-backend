"""Temporary authenticated assessment helpers; never imported by the production entry."""
import asyncio,os,re
from datetime import datetime,timedelta,timezone
from fastapi import HTTPException,Request
from pydantic import BaseModel,Field
PROJECT='ysw-january-staging'
class TestRecording(BaseModel):
    path:str=Field(pattern=r'^recordings/[A-Za-z0-9_-]{1,128}/synthetic-revoke-[0-9]+\.mp3$',max_length=300)
def validate_stage():
    if os.getenv('YSW_ENV')!='staging' or os.getenv('FIREBASE_PROJECT_ID')!=PROJECT:raise RuntimeError('Diagnostics require the isolated staging project')
def install(app,security=None):
    validate_stage()
    if security is None:
        from request_security import security
    async def admin(request):
        p,_=await security.principal(request)
        if p.role!='admin':raise HTTPException(403,'Staging test administrator required.')
        if security.identity.app.project_id!=PROJECT:raise HTTPException(503,'Staging project mismatch.')
    @app.get('/_staging/diagnostics/allowance')
    async def logs(request:Request):
        await admin(request)
        def read():
            from google.auth.transport.requests import AuthorizedSession
            credential=security.identity.app.credential.get_credential()
            session=AuthorizedSession(credential)
            since=(datetime.now(timezone.utc)-timedelta(minutes=45)).isoformat()
            q=session.post('https://logging.googleapis.com/v2/entries:list',json={'resourceNames':['projects/'+PROJECT],'filter':f'resource.type="cloud_run_revision" AND resource.labels.service_name="consumestoryschool" AND severity>=ERROR AND timestamp>="{since}"','pageSize':10,'orderBy':'timestamp desc'},timeout=20)
            data=q.json()
            if q.status_code!=200:return {'upstreamStatus':q.status_code,'errorStatus':data.get('error',{}).get('status','unknown')}
            result=[]
            for entry in data.get('entries',[]):
                message=entry.get('textPayload') or entry.get('jsonPayload',{}).get('message','')
                message=str(message)
                if re.search(r'Bearer|PRIVATE KEY|downloadTokens',message,re.I):message='Sensitive diagnostic text omitted'
                result.append({'timestamp':entry.get('timestamp'),'message':message[:1000]})
            return {'upstreamStatus':200,'entries':result}
        return await asyncio.to_thread(read)
    @app.get('/_staging/diagnostics/permissions')
    async def permissions(request:Request):
        await admin(request)
        def read_permissions():
            from google.auth.transport.requests import AuthorizedSession
            credential=security.identity.app.credential.get_credential()
            session=AuthorizedSession(credential)
            wanted=['cloudfunctions.functions.get','cloudfunctions.functions.update','cloudfunctions.functions.sourceCodeSet','cloudbuild.builds.create','iam.serviceAccounts.actAs','logging.logEntries.list','storage.objects.create','serviceusage.services.use']
            response=session.post('https://cloudresourcemanager.googleapis.com/v1/projects/'+PROJECT+':testIamPermissions',json={'permissions':wanted},timeout=20)
            payload=response.json()
            return {'upstreamStatus':response.status_code,'serviceAccount':getattr(credential,'service_account_email',None),'allowed':payload.get('permissions',[]),'errorStatus':payload.get('error',{}).get('status')}
        return await asyncio.to_thread(read_permissions)
    @app.post('/_staging/recordings/revoke-test-token')
    async def revoke(body:TestRecording,request:Request):
        await admin(request)
        def change():
            from firebase_admin import storage
            bucket=storage.bucket(app=security.identity.app)
            if bucket.name!=PROJECT+'.firebasestorage.app':raise HTTPException(503,'Staging bucket mismatch.')
            blob=bucket.blob(body.path);blob.reload(timeout=10,retry=None)
            metadata=dict(blob.metadata or{});metadata.pop('firebaseStorageDownloadTokens',None);blob.metadata=metadata
            blob.patch(if_metageneration_match=blob.metageneration,timeout=10,retry=None)
            return {'ok':True,'downloadTokenPresent':bool((blob.metadata or{}).get('firebaseStorageDownloadTokens'))}
        return await asyncio.to_thread(change)
