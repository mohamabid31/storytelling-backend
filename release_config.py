"""Explicit release capacity policy; never point production at staging fixtures."""
import os

PRODUCTION_PROJECT = 'yourstoryworld-df05d'
STAGING_PROJECT = 'ysw-january-staging'

def optimised_queue(env):
    mode = env.get('YSW_ENV','')
    project = env.get('FIREBASE_PROJECT_ID','')
    opt = env.get('YSW_CAPACITY_PROFILE','')
    if opt not in ('','baseline','classroom-v24'):
        raise RuntimeError('Unknown YSW capacity profile')
    if mode == 'staging' and project == STAGING_PROJECT:
        return opt != 'baseline'
    if opt == 'classroom-v24':
        if (mode != 'production' or project != PRODUCTION_PROJECT
                or env.get('FIREBASE_STORAGE_BUCKET') not in
                {PRODUCTION_PROJECT+'.appspot.com',PRODUCTION_PROJECT+'.firebasestorage.app'}
                or env.get('FIRESTORE_EMULATOR_HOST') or env.get('FIREBASE_AUTH_EMULATOR_HOST')
                or env.get('YSW_TEST_MODE') == '1'
                or env.get('YSW_ALLOWANCE_CONTRACT') != 'reviewed-v1'):
            raise RuntimeError('Classroom profile requires reviewed production identity and allowance contract')
        return True
    return False

def narration_enabled(env):
    value=env.get('YSW_NARRATION_ENABLED','1')
    if value not in ('0','1'):
        raise RuntimeError('Unknown narration setting')
    return value=='1'

OPTIMISED_QUEUE=optimised_queue(os.environ)
NARRATION_ENABLED=narration_enabled(os.environ)
