"""Optional staging-only credential transport for a connected hosting secret store."""
import json
PROJECT='ysw-january-staging'
ENV_NAME='YSW_STAGING_FIREBASE_SERVICE_ACCOUNT_JSON'
def stage_account(env):
    raw=env.get(ENV_NAME)
    if not raw:return None
    if env.get('YSW_ENV')!='staging' or env.get('FIREBASE_PROJECT_ID')!=PROJECT:raise RuntimeError('Staging credential transport requires the isolated project')
    if not isinstance(raw,str) or len(raw)>32768:raise RuntimeError('Invalid staging credential configuration')
    try:account=json.loads(raw)
    except (ValueError,TypeError):raise RuntimeError('Invalid staging credential configuration') from None
    if not isinstance(account,dict) or account.get('type')!='service_account' or account.get('project_id')!=PROJECT:raise RuntimeError('Credential must belong to the isolated staging project')
    if not str(account.get('client_email','')).endswith('@'+PROJECT+'.iam.gserviceaccount.com'):raise RuntimeError('Credential identity must belong to staging')
    if account.get('token_uri')!='https://oauth2.googleapis.com/token':raise RuntimeError('Unexpected staging credential token service')
    if not isinstance(account.get('private_key'),str) or not account['private_key'].startswith('-----BEGIN PRIVATE KEY-----'):raise RuntimeError('Invalid staging credential configuration')
    return account

def initialise_stage_identity(env):
    account=stage_account(env)
    if account is None:return False
    import firebase_admin
    from firebase_admin import credentials
    try:app=firebase_admin.get_app()
    except ValueError:app=firebase_admin.initialize_app(credentials.Certificate(account),{'projectId':PROJECT,'storageBucket':PROJECT+'.firebasestorage.app'})
    if app.project_id!=PROJECT:raise RuntimeError('Existing Firebase identity is not isolated staging')
    return True
