"""Temporary staging-only recovery permission probe. No exports or configuration writes."""
import asyncio,os
from fastapi import HTTPException,Request
PROJECT='ysw-january-staging'
PERMISSIONS=['datastore.databases.get','datastore.databases.create','datastore.databases.export','datastore.databases.import','datastore.backups.list','firebaseauth.users.get','firebaseauth.configs.getHashConfig']

def validate_stage(env):
    if env.get('YSW_ENV')!='staging' or env.get('FIREBASE_PROJECT_ID')!=PROJECT:
        raise RuntimeError('Recovery assessment is restricted to isolated staging')
    if env.get('FIREBASE_AUTH_EMULATOR_HOST') or env.get('FIRESTORE_EMULATOR_HOST'):
        raise RuntimeError('Managed staging is required')

def probe_access(app):
    from google.auth.transport.requests import AuthorizedSession
    if app.project_id!=PROJECT:raise RuntimeError('Unexpected assessment project')
    credential=app.credential.get_credential()
    if getattr(credential,'project_id',None)!=PROJECT:raise RuntimeError('Staging credential required')
    session=AuthorizedSession(credential)
    result={'project':PROJECT,'serviceAccount':getattr(credential,'service_account_email',None),'readOnly':True}
    response=session.post(f'https://cloudresourcemanager.googleapis.com/v1/projects/{PROJECT}:testIamPermissions',json={'permissions':PERMISSIONS},timeout=12)
    result['projectPermissionHttpStatus']=response.status_code
    allowed=set(response.json().get('permissions',[])) if response.status_code==200 else set()
    result['projectPermissions']={p:(p in allowed if response.status_code==200 else None) for p in PERMISSIONS}
    bucket=PROJECT+'.firebasestorage.app'
    wanted=['storage.objects.get','storage.objects.create','storage.objects.delete','storage.buckets.get']
    response=session.get(f'https://storage.googleapis.com/storage/v1/b/{bucket}/iam/testPermissions',params=[('permissions',p) for p in wanted],timeout=12)
    result['storagePermissionHttpStatus']=response.status_code
    allowed=set(response.json().get('permissions',[])) if response.status_code==200 else set()
    result['storagePermissions']={p:(p in allowed if response.status_code==200 else None) for p in wanted}
    response=session.get(f'https://storage.googleapis.com/storage/v1/b/{bucket}',params={'fields':'location,versioning,softDeletePolicy,retentionPolicy,iamConfiguration(publicAccessPrevention)'},timeout=12)
    result['storageConfigurationHttpStatus']=response.status_code
    if response.status_code==200:result['storageConfiguration']=response.json()
    response=session.get(f'https://firestore.googleapis.com/v1/projects/{PROJECT}/databases/(default)',timeout=12)
    result['databaseConfigurationHttpStatus']=response.status_code
    if response.status_code==200:
        value=response.json();result['databaseConfiguration']={k:value.get(k) for k in ['locationId','type','pointInTimeRecoveryEnablement','deleteProtectionState','versionRetentionPeriod']}
    session.close();return result

def install(app):
    validate_stage(os.environ)
    slots=asyncio.Semaphore(1)
    async def admin_work(request:Request, do_roundtrip:bool):
        import firebase_admin
        from firebase_admin import auth,firestore
        header=request.headers.get('authorization','')
        if not header.startswith('Bearer ') or len(header)>8200:raise HTTPException(401,'Sign in required')
        def work():
            try:fb=firebase_admin.get_app()
            except ValueError:fb=firebase_admin.initialize_app(options={'projectId':PROJECT,'storageBucket':PROJECT+'.firebasestorage.app'})
            if fb.project_id!=PROJECT:raise HTTPException(503,'Incorrect staging configuration')
            try:claims=auth.verify_id_token(header[7:],app=fb,check_revoked=True)
            except Exception:raise HTTPException(401,'Sign in required') from None
            profile=firestore.client(app=fb).collection('users').document(claims['uid']).get(timeout=8).to_dict() or {}
            if profile.get('role')!='admin':raise HTTPException(403,'Assessment administrator required')
            try:
                if do_roundtrip:
                    from readiness_roundtrip import run
                    from staging_app import AUDIO
                    return run(fb,AUDIO)
                return probe_access(fb)
            except HTTPException:raise
            except Exception as error:return {'project':PROJECT,'readOnly':True,'probeErrorType':type(error).__name__}
        if slots.locked():raise HTTPException(503,'Assessment check already running')
        async with slots:return await asyncio.to_thread(work)

    @app.get('/_assessment/recovery/access')
    async def access(request:Request):
        return await admin_work(request,False)

    @app.post('/_assessment/recovery/roundtrip')
    async def roundtrip(request:Request):
        return await admin_work(request,True)
