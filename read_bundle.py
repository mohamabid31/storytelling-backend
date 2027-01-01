"""Staging compact reading contract, with deterministic formatting and safe rejection codes."""
import json
import re
import unicodedata

class StoryBundleError(ValueError):
    """Only a fixed diagnostic code is passed to logs, never model or pupil text."""

def _text(value):
    return value.strip() if isinstance(value, str) else ""

def _normal(value):
    return unicodedata.normalize("NFC", value).replace("’", "'").casefold()

def _word_pattern(word):
    return re.compile(r"(?<!\w)" + re.escape(_normal(word)) + r"(?!\w)")

def _example(body, word):
    # Derive a real sentence/fragment from the story rather than asking the model to repeat it.
    pattern = _word_pattern(word)
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
        sentence = sentence.strip()
        if sentence and pattern.search(_normal(sentence)):
            return sentence
    return ""

def _json_object(raw):
    if not isinstance(raw, str):
        raise StoryBundleError("invalid_json_type")
    raw = raw.strip()
    # Accept only a complete JSON object, optionally in a single markdown fence.
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1)
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        raise StoryBundleError("invalid_json") from None
    if not isinstance(parsed, dict):
        raise StoryBundleError("invalid_json_object")
    return parsed

def parse_read_bundle(raw, cfg, question_count=3):
    data = _json_object(raw)
    title = _text(data.get("title"))
    body = _text(data.get("body"))
    if not title or not body:
        legacy = _text(data.get("story")).replace("\r\n", "\n")
        line = re.match(r"^\s*Title\s*:\s*([^\n]+)\n", legacy, flags=re.IGNORECASE)
        if not line:
            raise StoryBundleError("invalid_story_format")
        title = line.group(1).strip()
        body = legacy[line.end():].strip()
    title = re.sub(r"^Title\s*:\s*", "", title, flags=re.IGNORECASE).strip()
    body = re.sub(r"\n?\[Word Count:\s*\d+\]\s*$", "", body, flags=re.IGNORECASE).strip()
    if not title or "\n" in title or len(title) > 200 or not body or len(body) > 60000:
        raise StoryBundleError("invalid_story_content")
    # Word count is computed from actual story text; do not ask the model to count.
    story = f"Title: {title}\n\n{body}\n\n[Word Count: {len(body.split())}]"
    issues = []
    vocab = []
    seen = set()
    items = data.get("targetVocabulary")
    if not isinstance(items, list):
        items = []
    for item in items:
        if not isinstance(item, dict):
            continue
        word = _text(item.get("word"))
        tier = _text(item.get("tier")).lower().replace(" ", "")
        definition = _text(item.get("definition"))
        synonyms = item.get("synonyms")
        example = _example(body, word) if word and len(word) <= 80 else ""
        if (not example or _normal(word) in seen or tier not in ("tier2", "tier3")
            or not definition or len(definition) > 600 or not isinstance(synonyms, list)):
            continue
        synonyms = list(dict.fromkeys(_text(x) for x in synonyms if _text(x)))[:2]
        if not synonyms:
            continue
        vocab.append({"word":word, "tier":tier, "definition":definition,
                      "exampleFromStory":example, "synonyms":synonyms})
        seen.add(_normal(word))
        if len(vocab) == cfg["count"]:
            break
    if len(vocab) != cfg["count"]:
        issues.append("vocabulary_incomplete")
    prepared = None
    if question_count:
        prepared = _parse_questions(data.get("questions"), question_count)
        if prepared is None:
            issues.append("comprehension_incomplete")
    # A valid story is not discarded because optional educational metadata is incomplete.
    # No synthetic answers or additional paid calls are generated here.
    return story, vocab, prepared, tuple(issues)


def _parse_questions(items, count):
    questions, answers, seen_questions = [], [], set()
    items = items
    if not isinstance(items, list):
        items = []
    for q in items:
        if not isinstance(q, dict):
            continue
        question = re.sub(r"^Question\s*:\s*", "", _text(q.get("question")), flags=re.IGNORECASE)
        choices = q.get("choices")
        answer = _text(q.get("correctAnswer")).upper()
        match = re.fullmatch(r"([ABC])(?:[.)])?", answer)
        if not isinstance(choices, list) or len(choices) != 3 or not match:
            continue
        choices = [re.sub(r"^[ABC][.)]\s+", "", _text(x), flags=re.IGNORECASE) for x in choices]
        if (not question or _normal(question) in seen_questions or not all(choices)
            or len(set(_normal(x) for x in choices)) != 3):
            continue
        questions.append("Question: " + question + "\n" + "\n".join(f"{letter}) {choice}" for letter, choice in zip("ABC", choices)))
        answers.append(match.group(1))
        seen_questions.add(_normal(question))
        if len(questions) == count:
            break
    if len(questions) != count:
        return None
    return {"mode":"multiple_choice","comprehensionQuestions":questions,"correctAnswers":answers}

def parse_comprehension(raw, count):
    data = _json_object(raw)
    result = _parse_questions(data.get("questions"), count)
    if result is None:
        raise StoryBundleError("comprehension_incomplete")
    return result


def repair_vocabulary(story, existing, raw, cfg):
    """Fill a missing educational field using only validated actual-story words."""
    data=_json_object(raw)
    extra=data.get("targetVocabulary")
    if not isinstance(extra,list):raise StoryBundleError("vocabulary_repair_incomplete")
    # Reuse exactly the same validator; existing metadata is correctly rechecked.
    merged=json.dumps({"story":story,"targetVocabulary":[*existing,*extra]},ensure_ascii=False)
    recovered,vocab,_,issues=parse_read_bundle(merged,cfg,question_count=0)
    if recovered!=story or len(vocab)!=cfg["count"] or "vocabulary_incomplete" in issues:
        raise StoryBundleError("vocabulary_repair_incomplete")
    return vocab
