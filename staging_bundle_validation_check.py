"""No-provider regression for compact response, optional error handling and story preservation."""
import copy
import json
from read_bundle import parse_read_bundle, parse_comprehension, StoryBundleError

cfg={"count":5}
base={
 "title":"The Garden Map",
 "body":"A curious child found a bright map. A gentle friend followed the friendly garden path.",
 "targetVocabulary":[{"word":w,"tier":"Tier 2","definition":"A short definition","synonyms":["sample"]} for w in ["curious","bright","gentle","friendly","garden"]],
 "questions":[{"question":q,"choices":["The map","The shoe","The hat"],"correctAnswer":"a)"} for q in ["What did the child find?","What did the friend see?","What did they carry?"]]
}
def parse(value):
    return parse_read_bundle(json.dumps(value), cfg)
story,vocab,questions,issues=parse(base)
assert story.startswith("Title: The Garden Map\n\n") and story.endswith("[Word Count: 15]")
assert len(vocab)==5 and all(v["word"] in v["exampleFromStory"] for v in vocab)
assert all(v["exampleFromStory"] in base["body"] for v in vocab)
assert questions["correctAnswers"]==["A","A","A"] and not issues
legacy=copy.deepcopy(base);legacy["story"]=story;del legacy["title"];del legacy["body"]
assert parse(legacy)==(story,vocab,questions,issues)
assert parse_read_bundle("```json\n"+json.dumps(base)+"\n```",cfg)==(story,vocab,questions,issues)
damaged=copy.deepcopy(base);damaged["targetVocabulary"][0]["word"]="unmentioned"
s,v,q,i=parse(damaged);assert s==story and len(v)==4 and q==questions and i==("vocabulary_incomplete",)
damaged=copy.deepcopy(base);damaged["questions"][0]["choices"]=["duplicate","Duplicate","different"]
s,v,q,i=parse(damaged);assert s==story and len(v)==5 and q is None and i==("comprehension_incomplete",)
damaged=copy.deepcopy(base);del damaged["questions"];del damaged["targetVocabulary"]
s,v,q,i=parse(damaged);assert s==story and v==[] and q is None and i==("vocabulary_incomplete","comprehension_incomplete")
for raw,reason in [("not JSON","invalid_json"),("[]","invalid_json_object"),(json.dumps({"story":"no title"}),"invalid_story_format"),(json.dumps({"title":"x\ny","body":"story"}),"invalid_story_content")]:
    try:parse_read_bundle(raw,cfg);raise AssertionError("invalid story accepted")
    except StoryBundleError as exc:assert str(exc)==reason
print("Compact/legacy/fenced contract, exact quotes, word count, optional partials, malformed story rejection: PASS")

deferred=copy.deepcopy(base);del deferred["questions"]
s,v,q,i=parse_read_bundle(json.dumps(deferred),cfg,question_count=0)
assert s==story and len(v)==5 and q is None and not i
for count in (1,3,5,7,8,10):
    payload={"questions":[{"question":f"Question {i+1}?","choices":["A","B","C"],"correctAnswer":"B"} for i in range(count)]}
    assert len(parse_comprehension(json.dumps(payload),count)["comprehensionQuestions"])==count
try:parse_comprehension(json.dumps({"questions":[]}),5);raise AssertionError("empty accepted")
except StoryBundleError as exc:assert str(exc)=="comprehension_incomplete"
print("Deferred story: no generated question dependency; on-demand requested counts 1/3/5/7/8/10 validated")

# Reserve candidates and a targeted repair must preserve story and prior items.
from read_bundle import repair_vocabulary
reserve=copy.deepcopy(base)
reserve["targetVocabulary"][0]["word"]="not-in-story"
reserve["targetVocabulary"].append({"word":"child","tier":"tier2","definition":"A young person","synonyms":["youngster"]})
s,v,q,i=parse_read_bundle(json.dumps(reserve),cfg,question_count=0)
assert s==story and len(v)==5 and not i
damaged=copy.deepcopy(deferred);damaged["targetVocabulary"].pop()
s,v,q,i=parse_read_bundle(json.dumps(damaged),cfg,question_count=0)
assert len(v)==4
fixed=repair_vocabulary(s,v,json.dumps({"targetVocabulary":[base["targetVocabulary"][-1]]}),cfg)
assert len(fixed)==5 and fixed[:4]==v
try:repair_vocabulary(s,v,json.dumps({"targetVocabulary":[{"word":"unknown","tier":"tier2","definition":"Not known","synonyms":["unclear"]}]}),cfg);raise AssertionError("invalid repair accepted")
except StoryBundleError as exc:assert str(exc)=="vocabulary_repair_incomplete"
print("Reserve candidates / exact targeted repair / invalid repair fail closed: PASS")
