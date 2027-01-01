"""Hosted assessment entry point. Never use for production or real users."""
import os,time,json,hashlib,base64,io
from pathlib import Path

def validate_stage(env):
    if env.get('YSW_ENV')!='staging' or env.get('FIREBASE_PROJECT_ID')!='ysw-january-staging':raise RuntimeError('Explicit YSW isolated staging project required')
    if env.get('FIREBASE_STORAGE_BUCKET') not in {'ysw-january-staging.appspot.com','ysw-january-staging.firebasestorage.app'}:raise RuntimeError('Own staging bucket required')
    if any(env.get(k) for k in ['OPENAI_API_KEY','FISH_API_KEY','PIXABAY_API_KEY','AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY','SENDGRID_API_KEY']):raise RuntimeError('Paid provider credentials must not be installed in this assessment service')
    if env.get('FIRESTORE_EMULATOR_HOST') or env.get('FIREBASE_AUTH_EMULATOR_HOST'):raise RuntimeError('Hosted assessment requires managed Firebase, not emulator substitution')
    delay=float(env.get('YSW_STAGING_PROVIDER_SECONDS','0.05'))
    if not 0<=delay<=10:raise RuntimeError('Synthetic provider delay must be between zero and ten seconds')
    return delay

DELAY=validate_stage(os.environ)
from staging_identity import initialise_stage_identity
initialise_stage_identity(os.environ)
os.environ['OPENAI_API_KEY']='synthetic-disabled-provider'
os.environ['AWS_EC2_METADATA_DISABLED']='true'
import dotenv,boto3
dotenv.load_dotenv=lambda *a,**k:False
AUDIO=base64.b64decode('SUQzBAAAAAAAIlRTU0UAAAAOAAADTGF2ZjYxLjcuMTAzAAAAAAAAAAAAAAD/83DAAAAAAAAAAAAASW5mbwAAAA8AAAAWAAAJsQAdHR0dKCgoKCgzMzMzPT09PT1ISEhIU1NTU1NeXl5eaWlpaWlzc3Nzfn5+fn6JiYmJlJSUlJSenp6enqmpqam0tLS0tL+/v7/KysrKytTU1NTf39/f3+rq6ur19fX19f////8AAAAATGF2YzYxLjE5AAAAAAAAAAAAAAAAJAQvAAAAAAAACbHI4dh3AAAAAAAAAAAAAAAAAP/zQMQAAAADSAAAAABMQU1FMy4xMDBVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NCxFsAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NAxKQAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80LEowAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80DEpAAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQsSjAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQMSkAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NCxKMAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NAxKQAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80LEowAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80DEpAAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQsSjAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQMSkAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NCxKMAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NAxKQAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80LEowAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVVVMQU1FMy4xMDBVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80DEpAAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQsSjAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVVUxBTUUzLjEwMFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVf/zQMSkAAADSAAAAABVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NCxKMAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVTEFNRTMuMTAwVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV//NAxKQAAANIAAAAAFVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVX/80LEowAAA0gAAAAAVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVU=')
class Polly:
    def synthesize_speech(self,**kw):return {'AudioStream':io.BytesIO(AUDIO)}
boto3.client=lambda *a,**k:Polly()
import main
from story_speech import StorySpeech,SpeechConfig
from fastapi.middleware.cors import CORSMiddleware

def chat(**kw):
    time.sleep(DELAY);prompt=kw['messages'][0]['content']
    if 'SYNTHETIC_PROVIDER_FAILURE' in prompt:raise RuntimeError('Synthetic provider failure')
    if 'Return a single strict JSON object' in prompt:
        n=int(__import__('re').search(r'Choose (?:exactly )?(\d+) distinct',prompt).group(1))
        words=['curious','gentle','bright','garden','map','path','friendly','explore','helpful','wonder']
        story='Title: Synthetic adventure '+hashlib.sha256(prompt.encode()).hexdigest()[:10]+'\n\nA curious gentle child found a bright map. They followed a friendly path to explore a helpful garden full of wonder.'
        content=json.dumps({'title':story.split('\n')[0][7:],'body':story.split('\n\n')[1],'targetVocabulary':[{'word':w,'tier':'tier2','definition':'A synthetic definition','synonyms':['sample']} for w in words[:n]]})
    elif 'Return a strict JSON object, no markdown' in prompt and 'multiple-choice comprehension' in prompt:
        n=int(__import__('re').search(r'Generate exactly (\d+) distinct',prompt).group(1))
        content=json.dumps({'questions':[{'question':f'Synthetic question {i+1}: What did the child find?','choices':['A map','A shoe','A hat'],'correctAnswer':'A'} for i in range(n)]})
    elif 'targetVocabulary' in prompt:content=json.dumps({'targetVocabulary':[{'word':'curious','definition':'Wanting to learn more','exampleFromStory':'The curious child found a map.','synonyms':['interested']}]})
    elif 'multiple-choice comprehension' in prompt:content='Question: What did the child find?\nA) A map\nB) A shoe\nC) A hat\nCorrect Answer: A'
    elif 'STRICT JSON ONLY' in prompt:content=json.dumps({'questions':[{'question':'What did the child find?','answerGuidance':{'keyPoints':['map']}}]})
    else:content='Title: Synthetic adventure '+hashlib.sha256(prompt.encode()).hexdigest()[:10]+'\n\nA curious child found a map. "Let us explore," she said. They followed the path to a friendly garden. This is a synthetic test story.'
    return {'choices':[{'message':{'content':content}}]}
main.chat_create_sync=chat
main.moderate_create_sync=lambda **kw:{'results':[{'flagged':False,'categories':{},'category_scores':{}}]}
speech=StorySpeech(Polly(),SpeechConfig(provider='fish',api_key='synthetic-disabled',voice_id='synthetic-disabled'))
def fish(text):time.sleep(DELAY);return AUDIO
speech._fish=fish;main.story_speech=speech
main.find_illustration=lambda *a,**k:{'image_url':'/static/staging.svg','status':'ready','source':'synthetic-fixture'}
main.app.add_middleware(CORSMiddleware,allow_origin_regex=r'^https://[a-zA-Z0-9-]+\.vercel\.app$',allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
app=main.app

# Temporary read-only access assessment, registered only after the strict stage guard.
