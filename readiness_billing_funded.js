// A failed renewal must not create a new funded allowance period or upgrade entitlements.
async function funded(stripe,sub){
 if(sub?.status==='trialing')return true;
 if(sub?.status!=='active'||!sub.latest_invoice)return false;
 const invoice=await stripe.invoices.retrieve(typeof sub.latest_invoice==='string'?sub.latest_invoice:sub.latest_invoice.id);
 const coversPeriod=(invoice?.lines?.data||[]).some(line=>Number(line?.period?.end)>=Number(sub.current_period_end));
 return invoice?.paid===true&&invoice?.status==='paid'&&coversPeriod;
}
async function preserveUnfundedStatus(db,{uid,orgId},sub,stripe){
 if(await funded(stripe,sub))return false;
 const payload={subscription:{status:sub?.status||'incomplete'}};
 if(uid)await db.doc('users/'+uid).set(payload,{merge:true});
 if(orgId){
  await Promise.all(['orgs/','schools/'].map(prefix=>db.doc(prefix+orgId).set(payload,{merge:true})));
  const q=await db.collection('users').where('orgId','==',orgId).where('role','in',['school_admin','admin']).limit(50).get();
  const writer=db.bulkWriter();q.forEach(doc=>writer.set(doc.ref,payload,{merge:true}));await writer.close();
 }
 return true;
}
module.exports={funded,preserveUnfundedStatus};
