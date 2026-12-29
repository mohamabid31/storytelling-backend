"""Temporary disposable recovery drill; hard-scoped to the isolated staging project."""
import base64,hashlib,json,secrets,uuid
PROJECT='ysw-january-staging'
PUBLIC_STAGE_KEY='AIzaSyCPJZtv2fK0TI_J1XJ0nvxw3N-MrUVWl7w'

def decode(value):return base64.urlsafe_b64decode(value+'='*(-len(value)%4))
def find_hash_config(value):
    if isinstance(value,dict):
        if isinstance(value.get('hashConfig'),dict):return value['hashConfig']
        for nested in value.values():
            result=find_hash_config(nested)
            if result:return result
    return None

def run(app,audio):
    from firebase_admin import auth,firestore,storage
    from google.auth.transport.requests import AuthorizedSession
    if app.project_id!=PROJECT:raise RuntimeError('Isolated staging required')
    credential=app.credential.get_credential()
    if getattr(credential,'project_id',None)!=PROJECT:raise RuntimeError('Isolated credential required')
    if not 0<len(audio)<=10000:raise RuntimeError('Small synthetic audio fixture required')
    bucket=storage.bucket(app=app)
    if bucket.name!=PROJECT+'.firebasestorage.app':raise RuntimeError('Own staging bucket required')
    result={'project':PROJECT,'scope':'Disposable new synthetic account, one Firestore document and one recording. Not a managed full-database restore.','checks':[],'cleanup':{}}
    def check(name,ok):
        result['checks'].append({'name':name,'passed':bool(ok)})
        if not ok:raise RuntimeError('Recovery check failed: '+name)
    # Do not persist Auth backup material unless bucket-level public access is ruled out.
    try:policy=bucket.get_iam_policy(requested_policy_version=3,timeout=10)
    except Exception as error:return {**result,'blocked':'Cannot verify private backup bucket IAM','errorType':type(error).__name__}
    public=any(any(m in {'allUsers','allAuthenticatedUsers'} for m in b.get('members',[])) for b in policy.bindings)
    if public:return {**result,'blocked':'Backup bucket has public IAM membership; no credentials were copied'}
    session=AuthorizedSession(credential)
    config_response=session.get(f'https://identitytoolkit.googleapis.com/admin/v2/projects/{PROJECT}/config',timeout=15)
    if config_response.status_code!=200:
        session.close();return {**result,'blocked':'Auth hash configuration unavailable','httpStatus':config_response.status_code}
    config=find_hash_config(config_response.json())
    if not config or not all(k in config for k in ['signerKey','rounds','memoryCost']):
        session.close();return {**result,'blocked':'Required Auth restore configuration missing'}
    tag='recoveryprobe-'+uuid.uuid4().hex[:20]
    email=tag+'@example.invalid';password=secrets.token_urlsafe(32)
    db=firestore.client(app=app);record=db.collection('users').document(tag)
    audio_path=f'recordings/{tag}/restore-test.mp3'
    original=bucket.blob(audio_path);archive_prefix='readiness-backups/'+tag+'/'
    account_backup=bucket.blob(archive_prefix+'auth-donor.json');data_backup=bucket.blob(archive_prefix+'data-donor.json');audio_backup=None
    created=False
    try:
        auth.create_user(uid=tag,email=email,password=password,app=app);created=True
        donor={'uid':tag,'email':email,'role':'free','storiesGenerated':2,'savedStories':[{'id':'synthetic-recovery','title':'Recovery story','profileKey':'reader'}],'savedWriting':[{'id':'synthetic-recovery-writing','text':'A synthetic ending.'}]}
        record.create(donor,timeout=10)
        original.upload_from_string(audio,content_type='audio/mpeg',if_generation_match=0,timeout=15)
        exported=None
        for i,user in enumerate(auth.list_users(max_results=1000,app=app).iterate_all()):
            if i>=2000:raise RuntimeError('Staging account safety bound exceeded')
            if user.uid==tag:exported=user;break
        check('native_auth_hash_and_salt_exported',bool(exported and exported.password_hash and exported.password_salt))
        saved={'uid':tag,'email':email,'passwordHash':exported.password_hash,'passwordSalt':exported.password_salt,'hashConfig':config}
        account_backup.cache_control='private, no-store';account_backup.upload_from_string(json.dumps(saved),content_type='application/json',if_generation_match=0,timeout=15)
        data_backup.upload_from_string(json.dumps(donor,sort_keys=True),content_type='application/json',if_generation_match=0,timeout=15)
        audio_backup=bucket.copy_blob(original,bucket,new_name=archive_prefix+'audio-donor.mp3',if_generation_match=0,timeout=15)
        # Only this freshly created, uniquely prefixed donor is removed; existing accounts are untouched.
        assert tag.startswith('recoveryprobe-') and email.endswith('@example.invalid')
        auth.delete_user(tag,app=app);record.delete(timeout=10);original.delete(timeout=10)
        check('disposable_firestore_document_absent',not record.get(timeout=10).exists)
        check('disposable_recording_absent',not original.exists(timeout=10))
        saved=json.loads(account_backup.download_as_bytes(timeout=15));h=saved['hashConfig']
        options=auth.UserImportHash.scrypt(key=decode(h['signerKey']),rounds=int(h['rounds']),memory_cost=int(h['memoryCost']),salt_separator=decode(h.get('saltSeparator','')))
        imported=auth.import_users([auth.ImportUserRecord(uid=tag,email=email,password_hash=decode(saved['passwordHash']),password_salt=decode(saved['passwordSalt']))],hash_alg=options,app=app)
        check('native_auth_import_success',imported.success_count==1 and imported.failure_count==0)
        record.create(json.loads(data_backup.download_as_bytes(timeout=15)),timeout=10)
        bucket.copy_blob(audio_backup,bucket,new_name=audio_path,if_generation_match=0,timeout=15)
        check('firestore_saved_data_exactly_restored',record.get(timeout=10).to_dict()==donor)
        restored=bucket.blob(audio_path).download_as_bytes(timeout=15)
        check('recording_bytes_exactly_restored',hashlib.sha256(restored).digest()==hashlib.sha256(audio).digest())
        login=session.post('https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword',params={'key':PUBLIC_STAGE_KEY},json={'email':email,'password':password,'returnSecureToken':True},timeout=15)
        check('original_password_logs_into_restored_uid',login.status_code==200 and login.json().get('localId')==tag)
        result['recordingBytes']=len(restored);result['recordingSha256']=hashlib.sha256(restored).hexdigest()
        result['backupAccess']='Private bucket verified without public IAM members; secret restore material never returned'
        result['passed']=True
    except Exception as error:
        result['passed']=False;result['errorType']=type(error).__name__
    finally:
        # No synthetic donor credentials or records remain after the drill.
        if created:
            try:auth.delete_user(tag,app=app);result['cleanup']['donorAuthRemoved']=True
            except auth.UserNotFoundError:result['cleanup']['donorAuthRemoved']=True
            except Exception:result['cleanup']['donorAuthRemoved']=False
            try:record.delete(timeout=10);result['cleanup']['donorDataRemoved']=True
            except Exception:result['cleanup']['donorDataRemoved']=False
        for name,obj in [('recording',bucket.blob(audio_path)),('authBackup',account_backup),('dataBackup',data_backup),('audioBackup',audio_backup)]:
            if obj is None:continue
            try:obj.delete(timeout=10);result['cleanup'][name+'Removed']=True
            except Exception as error:
                from google.api_core.exceptions import NotFound
                result['cleanup'][name+'Removed']=isinstance(error,NotFound)
        session.close()
    return result
