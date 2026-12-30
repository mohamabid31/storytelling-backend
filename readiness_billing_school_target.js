// Resolve a paid school's existing server-owned membership before refreshing billing.
async function verifiedSchoolTarget(db,uid,pkg,sub){
 if(pkg?.packageKind!=='school')return null;
 const u=(await db.doc('users/'+uid).get()).data()||{};
 if(u.role!=='school_admin')return null; // New purchasers are bootstrapped separately.
 const org=u.orgId||u.schoolId;
 if(!org||(u.orgId&&u.schoolId&&u.orgId!==u.schoolId))throw Error('School membership mismatch');
 const snap=await db.doc('schools/'+org).get();
 if(!snap.exists)throw Error('Verified school record is missing');
 const school=snap.data()||{},customer=typeof sub.customer==='string'?sub.customer:sub.customer?.id;
 const expected=school.subscription?.stripe?.customerId||u.subscription?.stripe?.customerId||u.stripeCustomerId;
 if(!customer||!expected||customer!==expected)throw Error('School billing customer mismatch');
 return org;
}
function schoolPerStudentCap(meta={}){return Number(meta.per_student_cap||meta.perStudentCap||0)||Number(meta.story_quota_month||0)||40;}
module.exports={verifiedSchoolTarget,schoolPerStudentCap};
