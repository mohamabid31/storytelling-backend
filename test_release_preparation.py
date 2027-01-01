"""Offline, targeted release delta tests; no provider, Firebase or production calls."""
import ast, os, unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from fastapi import HTTPException
import release_config as c
import openai_transport as t

PROD={'YSW_ENV':'production','FIREBASE_PROJECT_ID':c.PRODUCTION_PROJECT,
      'FIREBASE_STORAGE_BUCKET':c.PRODUCTION_PROJECT+'.firebasestorage.app',
      'YSW_ALLOWANCE_CONTRACT':'reviewed-v1','YSW_CAPACITY_PROFILE':'classroom-v24'}
STAGE={'YSW_ENV':'staging','FIREBASE_PROJECT_ID':c.STAGING_PROJECT}
class ProfileTests(unittest.TestCase):
    def test_baseline_default(self):self.assertFalse(c.optimised_queue({}))
    def test_stage_unchanged(self):self.assertTrue(c.optimised_queue(STAGE))
    def test_production_opt_in(self):self.assertTrue(c.optimised_queue(PROD))
    def test_production_default(self):self.assertFalse(c.optimised_queue({**PROD,'YSW_CAPACITY_PROFILE':''}))
    def test_seeded_baseline(self):self.assertFalse(c.optimised_queue({**STAGE,'YSW_CAPACITY_PROFILE':'baseline'}))
    def test_reject_mismatch(self):
        for key,value in [('YSW_ENV','staging'),('FIREBASE_PROJECT_ID',c.STAGING_PROJECT),('FIREBASE_STORAGE_BUCKET','other'),('YSW_ALLOWANCE_CONTRACT',''),('FIRESTORE_EMULATOR_HOST','localhost:9000'),('YSW_TEST_MODE','1'),('YSW_CAPACITY_PROFILE','typo')]:
            with self.subTest(key=key),self.assertRaises(RuntimeError):c.optimised_queue({**PROD,key:value})
    def test_narration(self):
        self.assertTrue(c.narration_enabled({}))
        self.assertFalse(c.narration_enabled({'YSW_NARRATION_ENABLED':'0'}))
        with self.assertRaises(RuntimeError):c.narration_enabled({'YSW_NARRATION_ENABLED':'maybe'})

class ProviderTests(unittest.TestCase):
    def call(self,status=200,body=None, moderation=False, timeout=False, **kwargs):
        captured=[]
        def handler(request):
            import json
            captured.append((request.url.path,json.loads(request.content)))
            if timeout:raise httpx.ReadTimeout('synthetic timeout')
            return httpx.Response(status,json=body)
        with httpx.Client(base_url='https://api.openai.com/v1/',transport=httpx.MockTransport(handler)) as client,patch.object(t,'_client',return_value=client),patch.dict(os.environ,{'OPENAI_API_KEY':'offline-test-only'}):
            try:
                result=t.moderate_create_sync(input='synthetic') if moderation else t.chat_create_sync(messages=[{'role':'user','content':'synthetic'}],**kwargs)
            except HTTPException as e:result=e
        self.assertEqual(len(captured),1)
        return result,captured[0]
    def chat(self,content='{"title":"Story"}',finish='stop',**kw):
        return {'choices':[{'message':{'content':content,**kw},'finish_reason':finish}]}
    def test_text_payload(self):
        result,(path,payload)=self.call(body=self.chat(),max_tokens=450,temperature=.4,response_format={'type':'json_object'})
        self.assertIsInstance(result,dict);self.assertEqual(path,'/v1/chat/completions')
        self.assertEqual(payload['model'],'gpt-6-luna');self.assertEqual(payload['reasoning_effort'],'none')
        self.assertEqual(payload['max_completion_tokens'],450);self.assertNotIn('max_tokens',payload)
        self.assertEqual(payload['response_format'],{'type':'json_object'});self.assertEqual(payload['temperature'],.4)
    def test_default_payload(self):
        _,(_,p)=self.call(body=self.chat());self.assertEqual(p['max_completion_tokens'],5000);self.assertNotIn('temperature',p)
    def test_429_no_retry(self):
        r,_=self.call(status=429,body={});self.assertEqual(r.status_code,503);self.assertIn('Retry-After',r.headers)
    def test_failure_no_retry(self):
        for status in (401,403,404,500):
            with self.subTest(status=status):
                r,_=self.call(status=status,body={});self.assertEqual(r.status_code,502)
    def test_timeout_no_retry(self):
        r,_=self.call(timeout=True);self.assertEqual(r.status_code,504)
    def test_incomplete_refusal(self):
        for body in (self.chat(finish='length'),self.chat(content=''),self.chat(refusal='refused'),{}):
            r,_=self.call(body=body);self.assertEqual(r.status_code,502)
    def test_key_guard(self):
        for key in ('','synthetic-disabled-provider'):
            with patch.dict(os.environ,{'OPENAI_API_KEY':key}),patch.object(t,'_client') as client:
                with self.assertRaises(HTTPException):t.chat_create_sync(messages=[])
                client.assert_not_called()
    def test_no_fallback(self):
        with patch.object(t,'_post') as post:
            with self.assertRaises(RuntimeError):t.chat_create_sync(messages=[],model='gpt-4.1')
            post.assert_not_called()
    def test_moderation(self):
        r,(path,p)=self.call(body={'results':[{'flagged':True,'categories':{'violence':True},'category_scores':{'violence':.9}}]},moderation=True)
        self.assertTrue(r['results'][0]['flagged']);self.assertEqual(path,'/v1/moderations');self.assertEqual(p['model'],'omni-moderation-latest')
    def test_invalid_moderation(self):
        r,_=self.call(body={'results':[{'flagged':False}]},moderation=True);self.assertEqual(r.status_code,502)
    def test_all_generation_routes_use_model_constant(self):
        tree=ast.parse(Path(__file__).with_name('main.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and any(k.arg=='model' for k in n.keywords)]
        self.assertEqual(len(calls),9)
        self.assertTrue(all(isinstance(k.value,ast.Name) and k.value.id in ('MODEL','MODERATION_MODEL') for n in calls for k in n.keywords if k.arg=='model'))

if __name__=='__main__': unittest.main(verbosity=2)
