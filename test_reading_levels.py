"""Exercise the actual handlers without provider calls or startup credentials."""
import ast, asyncio, hashlib, json, logging, re, types, unittest
from pathlib import Path
from typing import List, Optional, Literal
from pydantic import BaseModel, ValidationError
from fastapi import HTTPException, FastAPI
from fastapi.testclient import TestClient
from reading_levels import ReadingLevel, LEVELS, language_guidance, story_length_guidance, vocabulary_band

ROOT = Path(__file__).parent
NAMES = {'CUSTOM_WORD_LIMITS','VOCAB_CONFIG','QUESTION_TIERING','SAFETY_BLOCK','StoryRequest','QuestionRequest','extract_story_body','generate_vocabulary_wordbank','generate_story','generate_questions'}
class Provider:
    def __init__(self): self.calls=[]
    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt=kwargs['messages'][0]['content']
        if 'targetVocabulary' in prompt: content='{"targetVocabulary": []}'
        elif 'STRICT JSON ONLY' in prompt: content='{"questions": [{"question": "Why did Sam stop?"}]}'
        elif 'multiple-choice comprehension' in prompt: content='Question: What did Sam find?\nA) A key\nB) A cup\nC) A hat\nCorrect Answer: A'
        else: content='Title: The Missing Key\n\nSam found a key beside the old bike.'
        return {'choices':[{'message':{'content':content}}]}

def load(path):
    tree=ast.parse(path.read_text()); nodes=[]
    for n in tree.body:
        name=getattr(n,'name',None)
        if isinstance(n,ast.Assign): name=getattr(n.targets[0],'id',None)
        if name in NAMES:
            if hasattr(n,'decorator_list'): n.decorator_list=[]
            nodes.append(n)
    provider=Provider()
    ns=dict(BaseModel=BaseModel,List=List,Optional=Optional,Literal=Literal,ReadingLevel=ReadingLevel,re=re,json=json,logger=logging.getLogger('tests'),HTTPException=HTTPException,
        language_guidance=language_guidance,story_length_guidance=story_length_guidance,vocabulary_band=vocabulary_band,openai=types.SimpleNamespace(ChatCompletion=provider))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns,provider

class ReadingLevelTests(unittest.TestCase):
    def setUp(self): self.ns,self.provider=load(ROOT/'main.py')
    def generate(self,age='10-13 years old',level='auto',length='short'):
        req=self.ns['StoryRequest'](genre='Adventure',length=length,ageGroup=age,readingLevel=level)
        return asyncio.run(self.ns['generate_story'](req))
    def test_legacy_main_prompt_unchanged(self):
        hashes=json.loads((ROOT/'legacy_prompt_hashes.json').read_text())
        for age in ['3-5 years old','6-9 years old','10-13 years old','14+ years old']:
            for length in ['short','medium','long']:
                self.generate(age,length=length)
                actual=hashlib.sha256(json.dumps(self.provider.calls[-2],sort_keys=True).encode()).hexdigest()
                self.assertEqual(hashes[age+'|'+length],actual)
    def test_all_ages_and_levels_keep_safety_and_age(self):
        for age in ['3-5 years old','6-9 years old','10-13 years old','14+ years old']:
            for level in LEVELS:
                for length in ['short','medium','long']:
                    result=self.generate(age,level,length)
                    prompt=self.provider.calls[-2]['messages'][0]['content']
                    self.assertIn(self.ns['SAFETY_BLOCK'],prompt)
                    self.assertIn('chronological age group: '+age,prompt)
                    self.assertIn(story_length_guidance(length,level),prompt)
                    self.assertEqual(result['readingSettings'],dict(ageGroup=age,readingLevel=level))
                    self.assertIn('must not introduce older or adult themes',prompt)
    def test_older_beginner_has_no_old_language_or_length_rule(self):
        self.generate(level='starting_out')
        prompt=self.provider.calls[-2]['messages'][0]['content']
        self.assertIn('60–90 words',prompt)
        self.assertIn('avoid babyish framing',prompt)
        self.assertIn('one clear storyline',prompt)
        self.assertIn('essential information explicit',prompt)
        self.assertNotIn('around 400 words',prompt)
        self.assertNotIn('Use richer vocabulary with descriptive sentences',prompt)
        vocab=self.provider.calls[-1]['messages'][0]['content']
        self.assertIn('Choose exactly 3 target words',vocab)
    def test_both_question_modes_use_reading_support_and_age_tiers(self):
        for mode in ['multiple_choice','constructed_response']:
            req=self.ns['QuestionRequest'](story='Sam found a key.',ageGroup='10-13 years old',readingLevel='starting_out',questionMode=mode)
            result=asyncio.run(self.ns['generate_questions'](req))
            prompt=self.provider.calls[-1]['messages'][0]['content']
            self.assertIn('very short sentences',prompt)
            for tier in self.ns['QUESTION_TIERING']['10-13 years old']: self.assertIn(tier,prompt)
            self.assertIn('comprehensionQuestions',result)
    def test_http_payload_validation_and_response(self):
        app=FastAPI()
        app.post("/generate")(self.ns["generate_story"])
        client=TestClient(app)
        payload=dict(genre="Adventure",length="short",ageGroup="14+ years old",readingLevel="starting_out")
        result=client.post("/generate",json=payload)
        self.assertEqual(result.status_code,200)
        self.assertEqual(result.json()["readingSettings"]["readingLevel"],"starting_out")
        calls=len(self.provider.calls)
        result=client.post("/generate",json={**payload,"readingLevel":"unknown"})
        self.assertEqual(result.status_code,422)
        self.assertEqual(len(self.provider.calls),calls)

    def test_invalid_level_rejected_and_legacy_default(self):
        self.assertEqual(self.ns['StoryRequest'](genre='Adventure',length='short',ageGroup='14+ years old').readingLevel,'auto')
        with self.assertRaises(ValidationError): self.ns['StoryRequest'](genre='Adventure',length='short',ageGroup='14+ years old',readingLevel='made_up')
        self.assertEqual(self.provider.calls,[])

class WritingTests(unittest.TestCase):
 def test_opening_and_picture_prompts_preserve_safety_and_do_not_supply_answer(self):
  for mode in ['story_starter','picture_prompt']:
   for age in ['3-5 years old','6-9 years old','10-13 years old','14+ years old']:
    ns,provider=load(ROOT/'main.py')
    request=ns['StoryRequest'](genre='Adventure',length='short',ageGroup=age,readingLevel='starting_out',generationMode=mode,storyDescription='A forest adventure',diversityMode=True)
    asyncio.run(ns['generate_story'](request))
    prompt=provider.calls[-2]['messages'][0]['content']
    self.assertIn(ns['SAFETY_BLOCK'],prompt)
    self.assertIn('Do not append a word count',prompt)
    self.assertNotIn('At the very end',prompt)
    self.assertIn('Do not',prompt)
    if mode=='story_starter':self.assertIn('outcome unresolved',prompt)
    else:self.assertIn('20 to 40 words',prompt)
 def test_rejects_unrecognised_task(self):
  ns,_=load(ROOT/'main.py')
  with self.assertRaises(ValidationError):ns['StoryRequest'](genre='Adventure',length='short',ageGroup='6-9 years old',generationMode='write_the_pupils_answer')

if __name__=='__main__': unittest.main(verbosity=2)

