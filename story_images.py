"""Story-related stock illustrations. No model calls or account/usage writes."""
import os
import re
import time
import random
import threading
from collections import Counter, OrderedDict
from pathlib import Path
from urllib.parse import urlsplit
import requests

# Only known visual subjects leave the server; names and raw story text never do.
SUBJECTS = {
 'football':'football soccer goalkeeper', 'cricket':'cricket batsman wicket',
 'basketball':'basketball', 'tennis':'tennis', 'swimming':'swimming swimmer pool',
 'space':'space astronaut astronauts spaceship spaceships rocket rockets planet planets galaxy galaxies moon lunar mars alien aliens',
 'rocket':'rocket rockets spaceship spaceships', 'astronaut':'astronaut astronauts', 'planet':'planet planets mars', 'moon':'moon lunar',
 'forest':'forest forests woodland woods tree trees', 'jungle':'jungle rainforest',
 'ocean':'ocean sea underwater coral reef dolphin dolphins whale whales fish',
 'beach':'beach beaches seaside sandcastle', 'pirate':'pirate pirates treasure ship ships',
 'castle':'castle castles knight knights princess prince kingdom', 'dragon':'dragon dragons',
 'dinosaur':'dinosaur dinosaurs prehistoric', 'unicorn':'unicorn unicorns',
 'fairy':'fairy fairies', 'wizard':'wizard wizards witch witches wand spells',
 'robot':'robot robots robotics', 'mountain':'mountain mountains hiking summit',
 'snow':'snow snowy snowman winter skiing', 'desert':'desert dunes camel camels',
 'farm':'farm farmer barn tractor', 'garden':'garden gardens gardening flowers flower',
 'zoo':'zoo safari giraffe giraffes elephant elephants lion lions zebra zebras',
 'dog':'dog dogs puppy puppies', 'cat':'cat cats kitten kittens', 'rabbit':'rabbit rabbits bunny',
 'fox':'fox foxes', 'bear':'bear bears', 'owl':'owl owls', 'bird':'bird birds robin eagle parrot',
 'horse':'horse horses pony ponies', 'penguin':'penguin penguins', 'turtle':'turtle turtles tortoise',
 'butterfly':'butterfly butterflies', 'bee':'bee bees', 'duck':'duck ducks duckling ducklings',
 'school':'school classroom teacher classroom playground', 'library':'library libraries book books',
 'train':'train trains railway locomotive', 'car':'car cars racing driver',
 'bicycle':'bicycle bicycles cycling cyclist bike bikes', 'bus':'bus buses',
 'aeroplane':'aeroplane airplane aircraft pilot pilots airport', 'boat':'boat boats sailing sailboat',
 'city':'city cities street streets skyscraper', 'village':'village villages cottage',
 'park':'park parks picnic', 'camping':'camping tent campfire', 'island':'island islands',
 'volcano':'volcano volcanoes volcanic lava', 'cave':'cave caves cavern',
 'river':'river rivers waterfall waterfalls', 'lake':'lake lakes pond',
 'rainbow':'rainbow rainbows', 'storm':'storm storms lightning thunder',
 'music':'music musical guitar piano violin orchestra', 'dance':'dance dancing dancer ballet',
 'painting':'painting painter artist drawing art', 'cooking':'cooking baking baker kitchen cake cookies',
 'birthday':'birthday birthdays party balloons', 'circus':'circus clown acrobat',
 'firefighter':'firefighter firefighters fireman firemen', 'hospital':'hospital doctor nurse ambulance',
 'detective':'detective detectives magnifying clues clue mystery', 'science':'science scientist laboratory experiment',
 'chess':'chess', 'hockey':'hockey', 'rugby':'rugby', 'skateboard':'skateboard skateboarding',
 'fishing':'fishing fisherman', 'superhero':'superhero superheroes', 'mermaid':'mermaid mermaids',
 'squirrel':'squirrel squirrels', 'hedgehog':'hedgehog hedgehogs', 'frog':'frog frogs',
 'tiger':'tiger tigers', 'monkey':'monkey monkeys', 'panda':'panda pandas',
}
GROUPS = {key:set(values.split())|{key} for key,values in SUBJECTS.items()}
CACHE_SECONDS = 24*60*60
CACHE_DIR = Path(os.getenv('STORY_IMAGE_CACHE_DIR', '/tmp/ysw-story-illustrations'))
_lock = threading.RLock()
_queries = OrderedDict()
_metadata = OrderedDict()


def tokens(text):
    return Counter(re.findall(r'[a-z]+', str(text or '').lower()))


def subjects(story='', title='', setting='', themes=None):
    # Actual narrative dominates settings; use hints only when there is no usable story.
    body=tokens(story); heading=tokens(title); hints=tokens(' '.join([setting or '',*(themes or [])]))
    scores={}
    for key,words in GROUPS.items():
        count=sum(body[w] for w in words)
        if count:
            scores[key]=min(count,8)+4*sum(min(heading[w],1) for w in words)+.3*sum(min(hints[w],1) for w in words)
    if not scores:
        scores={key:sum(hints[w] for w in words) for key,words in GROUPS.items() if any(hints[w] for w in words)}
    return sorted(scores,key=lambda key:-scores[key]),scores


def _cached(cache,key):
    with _lock:
        item=cache.get(key)
        if item and time.monotonic()-item[0]<CACHE_SECONDS:
            cache.move_to_end(key)
            return item[1]
        cache.pop(key,None)
    return None


def _put(cache,key,value,limit):
    with _lock:
        cache[key]=(time.monotonic(),value);cache.move_to_end(key)
        while len(cache)>limit:cache.popitem(last=False)


def _api(params,api_key):
    response=requests.get('https://pixabay.com/api/',params={
        'key':api_key,'image_type':'illustration','safesearch':'true',
        'editors_choice':'false','orientation':'horizontal','min_width':640,'per_page':40,**params},timeout=(2,5))
    response.raise_for_status()
    data=response.json()
    if not isinstance(data,dict) or not isinstance(data.get('hits'),list):
        raise ValueError('Invalid image search response')
    return data['hits']


def _search(query,api_key):
    hits=_cached(_queries,query)
    if hits is None:
        hits=_api({'q':query},api_key);_put(_queries,query,hits,128)
    return hits


def safe_image_url(url):
    try:
        p=urlsplit(str(url or ''))
        return p.scheme=='https' and p.hostname in {'cdn.pixabay.com','pixabay.com'} and not p.username and not p.password and p.port in {None,443}
    except ValueError:
        return False



def rank(hits,ordered,scores,exclude_ids):
    if not ordered:return []
    primary=ordered[0];excluded={str(i) for i in exclude_ids};result=[]
    for hit in hits:
        if not isinstance(hit,dict) or not str(hit.get('id','')).isdigit():continue
        if hit.get('type') not in {'illustration','vector'}:continue
        if not safe_image_url(hit.get('webformatURL')):continue
        tags=tokens(hit.get('tags','')+' '+urlsplit(hit.get('pageURL','')).path.replace('-',' '))
        # Prefer scene illustrations over logos, greetings and collections of objects.
        unsuitable={'logo','icon','icons','pattern','wallpaper','greeting','card','sticker','stickers','infographic','collage','typography','poster','template','heads','breeds','toys'}
        if any(tags[w] for w in unsuitable):continue
        width=hit.get('webformatWidth',0);height=hit.get('webformatHeight',0)
        if width and height and width<height*1.2:continue
        # Never trade away the main subject merely to avoid a repeat.
        if not any(tags[w] for w in GROUPS[primary]):continue
        score=sum(weight for key,weight in scores.items() if any(tags[w] for w in GROUPS[key]))
        result.append((score,str(hit['id']) in excluded,hit))
    if not result:return []
    best=max(item[0] for item in result)
    suitable=[item for item in result if item[0]>=best*.75]
    fresh=[item for item in suitable if not item[1]]
    return sorted(fresh or suitable,key=lambda item:-item[0])[:8]


def _download(hit):
    image_id=int(hit['id']);url=hit['webformatURL']
    if not safe_image_url(url):raise ValueError('Invalid image host')
    CACHE_DIR.mkdir(parents=True,exist_ok=True)
    path=CACHE_DIR/f'{image_id}.image'
    # Bound temporary disk usage. Missing entries rehydrate by provider ID after restart.
    with _lock:
        files=sorted(CACHE_DIR.glob('*.image'),key=lambda f:f.stat().st_mtime)
        for old in files[:-255]:old.unlink(missing_ok=True)
    response=requests.get(url,timeout=(2,6),stream=True,allow_redirects=False)
    try:
        response.raise_for_status()
        if response.status_code!=200:raise ValueError('Image redirected')
        data=bytearray()
        for chunk in response.iter_content(65536):
            data.extend(chunk)
            if len(data)>4*1024*1024:raise ValueError('Image too large')
        raw=bytes(data)
        if raw.startswith(b'\xff\xd8\xff'):mime='image/jpeg'
        elif raw.startswith(b'\x89PNG\r\n\x1a\n'):mime='image/png'
        elif raw[:4]==b'RIFF' and raw[8:12]==b'WEBP':mime='image/webp'
        else:raise ValueError('Invalid image bytes')
        import tempfile
        with tempfile.NamedTemporaryFile(dir=CACHE_DIR,delete=False) as f:
            f.write(raw);tmp=Path(f.name)
        tmp.replace(path)
        _put(_metadata,str(image_id),{'hit':hit,'mime':mime},512)
        return path,mime
    finally:response.close()


def image_file(image_id,api_key):
    key=str(int(image_id));cached=_cached(_metadata,key);path=CACHE_DIR/f'{key}.image'
    if cached and path.exists() and time.time()-path.stat().st_mtime<CACHE_SECONDS:
        return path,cached['mime']
    hits=[cached['hit']] if cached else _api({'id':key},api_key)
    hit=next((h for h in hits if str(h.get('id'))==key and h.get('type') in {'illustration','vector'}),None)
    if not hit:raise ValueError('Image unavailable')
    return _download(hit)


def find_illustration(api_key,story='',title='',setting='',themes=None,exclude_ids=None):
    ordered,scores=subjects(story,title,setting,themes)
    if not ordered:return {'image_url':None,'status':'no_match'}
    queries=[]
    if len(ordered)>1:queries.append(' '.join(ordered[:2]))
    if len(ordered)==1:
        activity_words={'running':{'run','runs','running','ran'},'flying':{'fly','flies','flying','flew'},'sleeping':{'sleep','sleeps','sleeping','slept'},'reading':{'read','reads','reading'},'playing':{'play','plays','playing','played'}}
        body=tokens(story)
        activity=next((word for word,forms in activity_words.items() if any(body[f] for f in forms)),None)
        if activity:queries.append(ordered[0]+' '+activity)
    queries.append(ordered[0])
    start=time.monotonic()
    for query in queries:
        if time.monotonic()-start>12:break
        try:choices=rank(_search(query,api_key),ordered,scores,exclude_ids or [])
        except (requests.RequestException,ValueError):continue
        if not choices:continue
        # Prefer the best relevance tier, rotating equally good available results.
        top=choices[0][0];pool=[item[2] for item in choices if item[0]==top]
        random.shuffle(pool)
        for hit in pool[:2]:
            try:_download(hit)
            except (requests.RequestException,ValueError,OSError):continue
            return {'image_url':f"/story-image/{hit['id']}",'image_id':str(hit['id']),
                    'image_alt':f"Stock illustration related to {', '.join(ordered[:2])}",
                    'status':'matched','source':'Pixabay','source_url':hit.get('pageURL','')}
    return {'image_url':None,'status':'no_match'}
