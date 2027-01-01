"""Bounded Chat Completions transport for the tested Luna model, with no automatic retries."""
import os
import threading
import httpx
from fastapi import HTTPException

MODEL = 'gpt-6-luna'
MODERATION_MODEL = 'omni-moderation-latest'
_local=threading.local()

def _client():
    if not hasattr(_local,'client'):
        _local.client=httpx.Client(base_url='https://api.openai.com/v1/',
            timeout=httpx.Timeout(30,connect=3),trust_env=False,
            transport=httpx.HTTPTransport(retries=0),
            limits=httpx.Limits(max_connections=1,max_keepalive_connections=1,keepalive_expiry=30))
    return _local.client

def _post(path, payload):
    key=os.getenv('OPENAI_API_KEY','')
    if not key or key.startswith('synthetic-'):
        raise HTTPException(503,'The story service is not configured.')
    try:
        response=_client().post(path,json=payload,headers={'Authorization':'Bearer '+key})
    except httpx.TimeoutException:
        raise HTTPException(504,'The story service took too long. Please try again later.')
    except httpx.RequestError:
        raise HTTPException(502,'The story service could not be reached.')
    if response.status_code==429:
        raise HTTPException(503,'The story service is busy. Please try again shortly.',headers={'Retry-After':'5'})
    if not response.is_success:
        raise HTTPException(502,'The story service could not complete the request.')
    try:
        return response.json()
    except ValueError:
        raise HTTPException(502,'The story service returned an invalid response.')

def chat_create_sync(*,messages,model=MODEL,max_tokens=5000,temperature=None,response_format=None):
    if model != MODEL:
        raise RuntimeError('Unknown or retired model. No fallback allowed.')
    payload={'model':MODEL,'messages':messages,
             'max_completion_tokens':min(10000,max(1,int(max_tokens))),
             'reasoning_effort':'none'}
    if temperature is not None:
        payload['temperature']=temperature
    if response_format is not None:
        payload['response_format']=response_format
    result=_post('chat/completions',payload)
    try:
        choice=result['choices'][0]
        content=choice['message']['content']
        if choice.get('finish_reason')!='stop' or not isinstance(content,str) or not content.strip() or choice['message'].get('refusal'):
            raise ValueError
    except (KeyError,IndexError,TypeError,ValueError):
        raise HTTPException(502,'The story service returned an incomplete response.')
    return result

def moderate_create_sync(*,input,model=MODERATION_MODEL):
    if model!=MODERATION_MODEL:
        raise RuntimeError('Unknown moderation model.')
    result=_post('moderations',{'model':model,'input':input})
    try:
        row=result['results'][0]
        if not isinstance(row['flagged'],bool) or not isinstance(row['categories'],dict) or not isinstance(row['category_scores'],dict):
            raise ValueError
    except (KeyError,IndexError,TypeError,ValueError):
        raise HTTPException(502,'Moderation returned an invalid response.')
    return result
