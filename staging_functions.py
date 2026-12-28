"""Temporary, fixed-candidate deployment helper for two isolated test functions only."""
import asyncio,hashlib,io,json,re,zipfile
from typing import Literal
from urllib.parse import urlparse
from fastapi import HTTPException,Request
from pydantic import BaseModel,Field
PROJECT='ysw-january-staging'
PARENT='projects/'+PROJECT+'/locations/us-central1'
API='https://cloudfunctions.googleapis.com/v2/'
FUNCTIONS={'getSchoolPool','consumeStorySchool'}
EXPECTED={'staging-entry.cjs': '210c36b860cc184aeef923560930c33d899fc74cdcf244ee42390112871ad928', 'package.json': '2e978c632197aec4cbd105b8cb58fae45ce001dac68ce42affcaa6dfb65a155c', 'index.js': '197e86001ef39f9d09df8e07d6124b2559cc2a0ee1bbde2d47dda855bb9c74aa', 'school-allowance.js': 'cbc4431e9089af8e7aa161ab8b3961aee34620fd2d622ee5262a042fd42bf06c'}
PATCH={'index.js': '711d87219ab674b42049d60de5749a0920d7f0555ca3736c6c0c1260aac0ac4f', 'school-allowance.js': 'cbc4431e9089af8e7aa161ab8b3961aee34620fd2d622ee5262a042fd42bf06c', 'bounded-student-scan.js': 'c46a353665e4338e88eab739f90fc0c8764af6e082cc72db0c5a2021970aad2b', 'coalesced-school-read.js': '93570d5fd08838a2ec06b777182240e7600729f5f006d41c87a1f401e35fd613'}
class Candidate(BaseModel):
    files:dict[str,str]
class Operation(BaseModel):
    name:str=Field(pattern=r'^projects/ysw-january-staging/locations/us-central1/operations/[A-Za-z0-9_-]+$',max_length=200)
def sha(b):return hashlib.sha256(b).hexdigest()
def check(response):
    if not response.ok:
        # Never return upstream URLs, headers, environment values or source content.
        d=response.json().get('error',{})
        raise HTTPException(502,{'upstreamStatus':response.status_code,'errorStatus':d.get('status'),'message':str(d.get('message',''))[:700]})
    return response.json()
def source(session,name):
    import requests
    meta=check(session.get(API+PARENT+'/functions/'+name,timeout=25))
    if meta.get('environment')!='GEN_2' or meta.get('buildConfig',{}).get('runtime')!='nodejs22' or meta.get('buildConfig',{}).get('entryPoint')!=name:raise HTTPException(409,'Unexpected staging function configuration')
    url=check(session.post(API+PARENT+'/functions/'+name+':generateDownloadUrl',json={},timeout=25))['downloadUrl']
    if urlparse(url).scheme!='https' or urlparse(url).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected source download host')
    r=requests.get(url,timeout=40);r.raise_for_status()
    if len(r.content)>5_000_000:raise HTTPException(409,'Unexpected source archive size')
    z=zipfile.ZipFile(io.BytesIO(r.content));items={}
    if sum(i.file_size for i in z.infolist())>15_000_000:raise HTTPException(409,'Unexpected expanded source size')
    for i in z.infolist():
        if i.is_dir():continue
        if i.filename.startswith('/') or '..' in i.filename.split('/') or '\\' in i.filename or 'node_modules' in i.filename.split('/'):raise HTTPException(409,'Unsafe source archive entry: '+i.filename[:150])
        # Firebase CLI can retain dotenv files in its uploaded bundle. Runtime
        # variables are already managed in serviceConfig, which this patch preserves.
        # Never read or repackage dotenv contents.
        if i.filename.rsplit('/',1)[-1].startswith('.env'):continue
        items[i.filename]=z.read(i)
    for key in ['staging-entry.cjs','package.json']:
        if sha(items.get(key,b''))!=EXPECTED[key]:raise HTTPException(409,'Staging source guard mismatch: '+key)
    return meta,items,sha(r.content)
def summary(meta,items,digest):
    c=meta.get('serviceConfig',{});b=meta.get('buildConfig',{})
    return {'name':meta['name'],'state':meta.get('state'),'updateTime':meta.get('updateTime'),'archiveSha256':digest,'fileHashes':{k:sha(v) for k,v in items.items()},'build':b.get('build'),'rollbackSource':b.get('source'),'runtime':b.get('runtime'),'entryPoint':b.get('entryPoint'),'limits':{k:c.get(k) for k in ['availableMemory','availableCpu','timeoutSeconds','maxInstanceCount','minInstanceCount','maxInstanceRequestConcurrency','serviceAccountEmail']},'secretBindings':[{'key':x.get('key'),'secret':x.get('secret'),'version':x.get('version')} for x in c.get('secretEnvironmentVariables',[])]}
def install(app,security):
    from staging_diagnostics import validate_stage
    validate_stage()
    lock=asyncio.Lock()
    async def admin(request):
        p,_=await security.principal(request)
        if p.role!='admin':raise HTTPException(403,'Staging test administrator required.')
        if security.identity.app.project_id!=PROJECT:raise HTTPException(503,'Staging project mismatch.')
    def session():
        from google.auth.transport.requests import AuthorizedSession
        return AuthorizedSession(security.identity.app.credential.get_credential())
    @app.get('/_staging/functions/{name}')
    async def inspect(name:Literal['getSchoolPool','consumeStorySchool'],request:Request):
        await admin(request)
        def read():
            with session() as s:
                m,f,h=source(s,name);return summary(m,f,h)
        return await asyncio.to_thread(read)
    @app.post('/_staging/functions/{name}/apply-bounded-candidate')
    async def apply(name:Literal['getSchoolPool','consumeStorySchool'],body:Candidate,request:Request):
        await admin(request)
        if set(body.files)!=set(PATCH) or any(len(v)>200_000 or sha(v.encode())!=PATCH[k] for k,v in body.files.items()):raise HTTPException(422,'Only the exact reviewed bounded candidate is accepted')
        if lock.locked():raise HTTPException(409,'A staging deployment request is already running')
        def change():
            import requests
            with session() as s:
                m,f,h=source(s,name)
                for k in ['index.js','school-allowance.js']:
                    if sha(f.get(k,b''))!=EXPECTED[k]:raise HTTPException(409,'Baseline source mismatch: '+k)
                before=summary(m,f,h)
                f.update({k:v.encode() for k,v in body.files.items()})
                out=io.BytesIO()
                with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
                    for k,v in sorted(f.items()):z.writestr(k,v)
                data=out.getvalue()
                upload=check(s.post(API+PARENT+'/functions:generateUploadUrl',json={'environment':'GEN_2'},timeout=30))
                url=upload['uploadUrl']
                if urlparse(url).scheme!='https' or urlparse(url).hostname!='storage.googleapis.com':raise HTTPException(502,'Unexpected upload host')
                r=requests.put(url,data=data,headers={'Content-Type':'application/zip'},timeout=40);r.raise_for_status()
                # Explicit field mask preserves entrypoint, limits, identities, secret bindings and IAM.
                op=check(s.patch(API+PARENT+'/functions/'+name,params={'updateMask':'buildConfig.source'},json={'name':m['name'],'buildConfig':{'source':{'storageSource':upload['storageSource']}}},timeout=40))
                return {'before':before,'candidateArchiveSha256':sha(data),'candidateFileHashes':PATCH,'operation':op.get('name'),'done':op.get('done',False),'error':op.get('error')}
        async with lock:return await asyncio.to_thread(change)
    @app.post('/_staging/functions-operation')
    async def poll(body:Operation,request:Request):
        await admin(request)
        def read():
            with session() as s:
                op=check(s.get(API+body.name,timeout=25));m=op.get('response',{})
                return {'name':op.get('name'),'done':op.get('done',False),'error':op.get('error'),'function':m.get('name'),'state':m.get('state'),'build':m.get('buildConfig',{}).get('build'),'updateTime':m.get('updateTime')}
        return await asyncio.to_thread(read)
