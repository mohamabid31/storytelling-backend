'use strict';
const https=require('node:https');
const {onRequest}=require('firebase-functions/v2/https');
const admin=require('firebase-admin');
const PROJECT='ysw-january-staging', API='https://ysw-january-readiness.onrender.com';
module.exports=baseline=>onRequest({timeoutSeconds:540,memory:'512MiB',maxInstances:1,concurrency:1},async(req,res)=>{
 if(req.path!=='/readinessProbe')return baseline.run(req,res);
 try{
  if(admin.app().options.projectId!==PROJECT && process.env.GCLOUD_PROJECT!==PROJECT)throw Error('Staging only');
  const auth=String(req.headers.authorization||'');if(!auth.startsWith('Bearer '))return res.status(401).json({error:'Sign in required'});
  let claims;try{claims=await admin.auth().verifyIdToken(auth.slice(7),true);}catch{return res.status(401).json({error:'Sign in required'});}
  const db=admin.firestore();const user=await db.doc('users/'+claims.uid).get();if(user.get('role')!=='admin')return res.status(403).json({error:'Assessment administrator required'});
  const job=String(req.query.job||req.body?.job||'');if(!/^[a-zA-Z0-9_-]{8,80}$/.test(job))return res.status(422).json({error:'Valid assessment ID required'});
  const ref=db.doc('readiness_assessment/independent_probe_v22/jobs/'+job);
  const previous=await ref.get();if(previous.exists)return res.json(previous.data());
  if(req.method!=='POST')return res.status(404).json({error:'Assessment not found'});
  const tokens=req.body?.tokens, teachers=req.body?.teachers||[],wait=!!req.body?.wait;
  if(!Array.isArray(tokens)||!tokens.length||tokens.length>250||tokens.some(t=>typeof t!=='string'||t.length>8192)||!Array.isArray(teachers)||teachers.length>5)return res.status(422).json({error:'Bounded synthetic fixture tokens required'});
  await ref.create({state:'running',startedAt:admin.firestore.FieldValue.serverTimestamp(),count:tokens.length,wait});
  const sockets=new Set(),connected=new Set();let opened=0,peakSockets=0,peakConnected=0;
  const agent=new https.Agent({keepAlive:true,maxSockets:300,maxFreeSockets:300});
  function request(url,token,body,headers={}){
   const target=new URL(url),raw=Buffer.from(JSON.stringify(body));
   return new Promise((resolve,reject)=>{
    const q=https.request(target,{method:'POST',agent,headers:{Authorization:'Bearer '+token,'Content-Type':'application/json','Content-Length':raw.length,...headers}},r=>{
     const chunks=[];let size=0;r.on('data',x=>{size+=x.length;if(size>1e6){q.destroy(Error('Response too large'));return;}chunks.push(x);});r.on('error',reject);
     r.on('end',()=>{const raw=Buffer.concat(chunks);let json;try{json=JSON.parse(raw);}catch{}resolve({status:r.statusCode,headers:r.headers,json,bytes:raw.length});});
    });
    if(target.origin===API)q.on('socket',s=>{if(!sockets.has(s)){sockets.add(s);opened++;peakSockets=Math.max(peakSockets,sockets.size);s.once('secureConnect',()=>{connected.add(s);peakConnected=Math.max(peakConnected,connected.size);});s.once('close',()=>{sockets.delete(s);connected.delete(s);});}});
    q.setTimeout(120000,()=>q.destroy(Error('Request timed out')));q.on('error',reject);q.end(raw);
   });
  }
  const sleep=ms=>new Promise(r=>setTimeout(r,ms));const outcomes=[];const started=performance.now();
  const staff=teachers.map(async t=>{const begin=performance.now();try{const r=await request('https://us-central1-'+PROJECT+'.cloudfunctions.net/getSchoolPool',t.token,{data:{orgId:t.schoolId}});return {status:r.status,ms:performance.now()-begin};}catch(e){return {error:e.name};}});
  async function one(token,i){
   const begin=performance.now(),key='independent-'+job+'-'+i,headers={'Idempotency-Key':key};const row={index:i,requestId:key,complete:false,busy:false,admissionRetries:0,narrationRetries:0,statuses:[]};
   try{
    const payload={genre:'Adventure',length:'Short',ageGroup:'6-9 years old',storyDescription:'Synthetic independent classroom probe '+job+' pupil '+i};let r;
    do{
     r=await request(API+'/generate',token,payload,headers);
     if(!wait||r.status!==503||!r.headers['retry-after']||!/busy/i.test(r.json?.detail||'')||performance.now()-begin>=180000)break;
     row.admissionRetries++;await sleep(Math.min(10000,Math.max(1000,Number(r.headers['retry-after'])*1000))+Math.random()*1500);
    }while(true);
    row.statuses.push(r.status);row.storyMs=performance.now()-begin;
    if(r.status!==200){row.busy=r.status===503;row.detail=String(r.json?.detail||'').slice(0,200);return;}
    const story=r.json.story;headers['X-Story-Generation']=r.json.generationId;
    for(const [path,body]of [['/generate_questions',{story}],['/mark_constructed_answer',{answer:'The child found a map.',answerGuidance:{keyPoints:['map']}}],['/tts',{text:story}]]){
     let q=await request(API+path,token,body,headers);
     if(wait&&path==='/tts')for(let n=0;n<5;n++){
      if(q.status!==503||!q.headers['retry-after']||!/busy/i.test(q.json?.detail||''))break;
      row.narrationRetries++;await sleep(Math.min(10000,Math.max(1000,Number(q.headers['retry-after'])*1000))+Math.random()*1000);q=await request(API+path,token,body,headers);
     }
     row.statuses.push(q.status);
    }
    row.complete=row.statuses.every(s=>s===200);
   }catch(e){row.transportError=e.name;row.transportDetail=String(e.message).slice(0,120);}
   finally{row.totalMs=performance.now()-begin;outcomes.push(row);}
  }
  try{
   await Promise.all(tokens.map(one));const teacherOutcomes=await Promise.all(staff);
   const p95=a=>a.length?[...a].sort((a,b)=>a-b)[Math.ceil(.95*a.length)-1]:null;
   const complete=outcomes.filter(x=>x.complete);
   const result={state:'done',count:tokens.length,complete:complete.length,busy:outcomes.filter(x=>x.busy).length,transportErrors:outcomes.filter(x=>x.transportError).length,otherFailures:outcomes.filter(x=>!x.complete&&!x.busy&&!x.transportError).length,usersWhoWaited:outcomes.filter(x=>x.admissionRetries>0).length,totalAdmissionRetries:outcomes.reduce((n,x)=>n+x.admissionRetries,0),storyP95Ms:p95(complete.map(x=>x.storyMs)),fourStepP95Ms:p95(complete.map(x=>x.totalMs)),wallMs:performance.now()-started,connectionsOpened:opened,peakBackendSockets:peakSockets,peakBackendConnectedSockets:peakConnected,httpVersion:'HTTP/1.1',scope:'Separate Google Cloud Functions Node.js generator in us-central1; public Render HTTPS entry points in Oregon; distinct real synthetic Auth pupils; no client connection cap below 300; no workspace proxy or colocated Render generator; AI mocked.',teacherOutcomes,outcomes};
   await ref.set(result);return res.json(result);
  }finally{agent.destroy();}
 }catch(e){return res.status(500).json({error:e.name,message:String(e.message).slice(0,200)});}
});
