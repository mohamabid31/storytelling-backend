// Staging-only entry: no paid AI or email; genuine test-only Stripe is explicitly gated.
const STRIPE_TARGETS=new Set(['createCheckoutSession','createCheckoutSessionHttp','createSubscriptionCheckoutSessionHttp','stripeWebhook','createPortalSession','createPortalSessionHttp','refreshSubscriptionDates','refreshSubscriptionDatesHttp','changeSubscriptionPlan','changeSubscriptionPlanHttp','createAddonCheckoutSessionHttp','createOrgPortalSession']);
function stripeTestEnabled(env){return env.YSW_STAGING_STRIPE_TEST_MODE==='true'&&STRIPE_TARGETS.has(env.FUNCTION_TARGET);}

function validateStage(env){
 let config={};try{config=JSON.parse(env.FIREBASE_CONFIG||'{}')}catch{throw Error('Invalid Firebase configuration')}
 const project=env.GCLOUD_PROJECT||env.GOOGLE_CLOUD_PROJECT||config.projectId;
 if(env.YSW_ENV!=='staging'||project!=='ysw-january-staging'||(config.projectId&&config.projectId!==project))throw Error('This entry runs only in ysw-january-staging');
 if(env.FIRESTORE_EMULATOR_HOST||env.FIREBASE_AUTH_EMULATOR_HOST||env.STORAGE_EMULATOR_HOST)throw Error('Managed staging cannot use emulators');
 for(const key of ['OPENAI_API_KEY','FISH_API_KEY','AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY'])if(env[key])throw Error('External-provider credentials forbidden in this staging entry');
 if(env.SENDGRID_API_KEY&&env.SENDGRID_API_KEY!=='staging_disabled_no_email')throw Error('Only the disabled email placeholder is permitted');
 if(stripeTestEnabled(env)){
  if(!/^sk_test_[A-Za-z0-9_]{16,}$/.test(env.STRIPE_SECRET_KEY||'')||(env.STRIPE_SECRET_KEY||'').startsWith('sk_test_staging_no_remote'))throw Error('Genuine Stripe test key required; live keys forbidden');
  if(env.YSW_STAGING_STRIPE_ACCOUNT_ID!=='acct_1S1DvHQW9Vpd9ojP')throw Error('Explicit authorised YSW sandbox account required');
  if(env.FUNCTION_TARGET==='stripeWebhook'&&!/^whsec_[A-Za-z0-9_]+$/.test(env.STRIPE_WEBHOOK_SECRET||''))throw Error('Separate staging webhook signing secret required');
 }else if(env.STRIPE_SECRET_KEY&&!env.STRIPE_SECRET_KEY.startsWith('sk_test_staging_no_remote'))throw Error('Only the disabled staging Stripe placeholder is permitted');
 return project;
}
module.exports.validateStage=validateStage;
module.exports.stripeTestEnabled=stripeTestEnabled;
if(process.env.YSW_VALIDATE_ONLY!=='1'){
 validateStage(process.env);
 const realStripe=require('stripe');
 const blocked=()=>{throw Error('Stripe API disabled in isolated staging; genuine sandbox billing remains a separate check')};
 const api=()=>new Proxy(blocked,{get:(t,key)=>key==='then'?undefined:api(),apply:blocked});
 function DisabledStripe(){return new Proxy({webhooks:new realStripe('sk_test_staging_no_remote').webhooks},{get:(t,key)=>key in t?t[key]:api()})}
 function TestOnlyStripe(key,options){
  if(!/^sk_test_/.test(key||''))throw Error('Live Stripe keys forbidden in staging');
  const client=new realStripe(key,options);
  const construct=client.webhooks.constructEvent.bind(client.webhooks);
  client.webhooks.constructEvent=(...args)=>{const event=construct(...args);if(event.livemode!==false)throw Error('Only sandbox Stripe events are accepted');return event;};
  return client;
 }
 require.cache[require.resolve('stripe')].exports=stripeTestEnabled(process.env)?TestOnlyStripe:DisabledStripe;
 const sendgridId=require.resolve('@sendgrid/mail');require.cache[sendgridId]={id:sendgridId,filename:sendgridId,loaded:true,exports:{setApiKey(){},send:async()=>[{statusCode:202,stagingEmailSuppressed:true}]}};
 const aiId=require.resolve('openai');require.cache[aiId]={id:aiId,filename:aiId,loaded:true,exports:class{constructor(){this.chat={completions:{create:async()=>({choices:[{message:{content:JSON.stringify({simpleDefinition:'Wanting to learn.',simpleExample:'A curious pupil asks a question.'})}}]})}}}}};
 process.env.OPENAI_API_KEY='synthetic-not-a-real-key';
 module.exports=require('./index.js');
}
