// functions/stripe.js

/* eslint-disable */
const { onCall, onRequest } = require("firebase-functions/v2/https");
const { defineSecret } = require("firebase-functions/params");
const { getApp, initializeApp } = require("firebase-admin/app");
const { getFirestore, FieldValue } = require("firebase-admin/firestore");
const { getAuth } = require("firebase-admin/auth");
const Stripe = require("stripe");

// ---- Admin init ----
try { getApp(); } catch { initializeApp(); }
const db = getFirestore();

// ---- Secrets (Gen 2, Secret Manager) ----
const STRIPE_SECRET_KEY = defineSecret("STRIPE_SECRET_KEY");
const STRIPE_WEBHOOK_SECRET = defineSecret("STRIPE_WEBHOOK_SECRET");

// ---- Helpers: Stripe key + client ----
function getStripeKey() {
  return (
    STRIPE_SECRET_KEY.value?.() ||
    process.env.STRIPE_SECRET_KEY ||
    process.env.STRIPE_SECRET || // legacy fallback
    ""
  );
}
let _stripe = null;
function getStripe() {
  if (_stripe) return _stripe;
  const key = getStripeKey();
  if (!key) throw new Error("Missing STRIPE_SECRET_KEY");
  _stripe = new Stripe(key, { apiVersion: "2024-06-20" });
  return _stripe;
}

// ---------- Small helpers ----------
const toLower = (s) => (s || "").trim().toLowerCase();
const int = (v, d = 0) => {
  const n = Number(v);
  return Number.isFinite(n) ? Math.floor(n) : d;
};

const crypto = require("crypto");

function stableJson(obj) {
  try {
    const keys = Object.keys(obj || {}).sort();
    const out = {};
    for (const k of keys) out[k] = obj[k];
    return JSON.stringify(out);
  } catch {
    return "";
  }
}

function sha256(s) {
  return crypto.createHash("sha256").update(String(s || "")).digest("hex");
}


function defaultCapFromPackageKey(packageKey) {
  const k = String(packageKey || "").toLowerCase();

  // ✅ Consumer plans (your new limits)
  if (k.includes("family_lite")) return 80;   // was 90
  if (k.includes("family"))      return 150;  // was 180 (Big Family)
  if (k.includes("personal"))    return 50;   // was 60

  // Free (leave as-is if you still want 3 here; UI shows 5 though)
  if (k.includes("free")) return 5;

  // Schools: this function is NOT what drives the per-student cap in index.js (that’s fixed at 40 there)
  // Keep as-is or change if you actually use it elsewhere
  if (k.includes("school")) return 60;

  return 0;
}


// NEW: compute fallback period end if Stripe hasn't populated yet
function computePeriodEndMs(sub, price) {
  if (sub?.current_period_end) return sub.current_period_end * 1000;
  if (sub?.trial_end) return sub.trial_end * 1000;

  const startMs = sub?.current_period_start ? sub.current_period_start * 1000 : null;
  const interval = price?.recurring?.interval;
  const count = price?.recurring?.interval_count || 1;
  if (!startMs || !interval) return null;

  const d = new Date(startMs);
  switch (interval) {
    case "year":  d.setFullYear(d.getFullYear() + count); break;
    case "month": d.setMonth(d.getMonth() + count); break;
    case "week":  d.setDate(d.getDate() + 7 * count); break;
    case "day":   d.setDate(d.getDate() + count); break;
    default: return null;
  }
  return d.getTime();
}

function derivePackage(price, product, quantity = 1) {
  const meta = { ...(product?.metadata || {}), ...(price?.metadata || {}) };
  let packageKey =
    meta.package_key ||
    price?.lookup_key ||
    product?.metadata?.package_key ||
    toLower(String(product?.name || "").replace(/\s+/g, "_"));

  packageKey =
    packageKey?.replace(/family[_\s]?lite/i, "family_lite")
               ?.replace(/big[_\s]?family/i, "family_big");

  const packageKind =
    meta.package_kind ||
    (packageKey?.includes("school")
      ? "school"
      : packageKey?.includes("family")
      ? "family"
      : packageKey === "free"
      ? "free"
      : "personal");

  const seatsStudents = int(meta.seats_students, 0) + int(meta.seats_students_per_unit, 0) * int(quantity, 1);
  const seatsFamily = int(meta.seats_family, 0);

  const displayName =
    meta.display_name ||
    (packageKind === "school" && seatsStudents ? `School Upto ${seatsStudents} - ${price?.recurring?.interval === "year" ? "Annual" : "Monthly"}` : product?.name || "Plan");

  const billingInterval = price?.recurring?.interval || meta.interval || null;

  return {
    packageKey,
    packageKind,
    displayName,
    seats: { students: seatsStudents, family: seatsFamily },
    billingInterval,
  };
}

function deriveEntitlements(meta, seats) {
  const storyQuotaPerMonth = meta.story_quota_month != null ? int(meta.story_quota_month, null) : null;
  const recordingsLimit    = meta.recordings_limit != null ? int(meta.recordings_limit, null) : null;
  const concurrentUsers    = meta.concurrent_users != null ? int(meta.concurrent_users, null)
                              : (seats.students || seats.family) || null;
  const strBool = (x) => x === true || String(x).toLowerCase() === "true";
  const features = {
    schoolDashboards: strBool(meta.school_dashboards),
    phonicsPlus: strBool(meta.phonics_plus),
  };
  return { storyQuotaPerMonth, recordingsLimit, concurrentUsers, features };
}

// Fallback: infer students from package key if Stripe metadata is missing
function inferStudentsFromPackageKey(key) {
  const k = String(key || "").toLowerCase();
  const m = k.match(/(\d{2,3})/);
  if (m) {
    const n = Number(m[1]);
    if (Number.isFinite(n)) return n;
  }
  if (k.includes("50")) return 50;
  if (k.includes("100")) return 100;
  if (k.includes("200")) return 200;
  return 50; // final fallback
}

// helper
function inferSeatsFromPackageKey(key) {
  const k = String(key || "").toLowerCase();
  if (k.includes("200")) return 200;
  if (k.includes("100")) return 100;
  if (k.includes("50"))  return 50;
  return 0;
}

// NEW: safe merge helper to avoid clobbering non-null period end with null
async function safeMerge(docPath, payload) {
  const ref = db.doc(docPath);
  const snap = await ref.get();
  if (snap.exists) {
    const cur = snap.data() || {};
    const existingEnd =
      cur?.subscription?.currentPeriodEnd ||
      cur?.package?.currentPeriodEnd ||
      null;

    const newEndSub = payload?.subscription?.currentPeriodEnd || null;
    const newEndPkg = payload?.package?.currentPeriodEnd || null;

    // If new value is null but we have an existing non-null, keep the existing
    if (!newEndSub && existingEnd && payload?.subscription) {
      payload.subscription.currentPeriodEnd = existingEnd;
    }
    if (!newEndPkg && existingEnd && payload?.package) {
      payload.package.currentPeriodEnd = existingEnd;
    }
  }
  await ref.set(payload, { merge: true });
}


function shouldRealignAnchor(prevEndMs, newStartMs, nowMs = Date.now()) {
  // ✅ Only realign if we truly had a previous period end stored.
  // This prevents new subscriptions (prevEndMs null) being treated as lapsed.
  if (prevEndMs == null) return false;

  const prev = Number(prevEndMs);
  if (!Number.isFinite(prev) || prev <= 0) return false;

  const graceMs = 5 * 60 * 1000;
  if (prev < (nowMs - graceMs)) return true;

  return false;
}


function toMs(val) {
  if (!val) return null;
  if (typeof val === "number") return val > 1e12 ? val : val * 1000; // secs→ms if needed
  if (val?._seconds) return val._seconds * 1000;                     // Firestore Timestamp
  const t = new Date(val).getTime();                                  // string/Date
  return Number.isFinite(t) ? t : null;
}


/** ---------- writers (users + orgs) ---------- */
async function writeUserSubscription(uid, email, sub) {
  const stripe = getStripe();
  const item = sub.items.data[0];
  const price = item?.price || null;
  const product = typeof price?.product === "object"
    ? price.product
    : price?.product
      ? await stripe.products.retrieve(String(price.product))
      : null;

  const qty = item?.quantity || 1;
  const pkg = derivePackage(price, product, qty);
  const schoolTarget=await require('./school-subscription-target').verifiedSchoolTarget(db,uid,pkg,sub);
  if(schoolTarget){await writeOrgSubscription(schoolTarget,sub);return;}
  if(await require('./funded-subscription').preserveUnfundedStatus(db,{uid},sub,stripe))return;
  const inferredSeats = inferSeatsFromPackageKey(pkg.packageKey);
  if (!pkg.seats?.students || pkg.seats.students <= 0) {
    pkg.seats = { ...(pkg.seats || {}), students: inferredSeats };
  }
  const meta = { ...(product?.metadata || {}), ...(price?.metadata || {}) };
  const ents = deriveEntitlements(meta, pkg.seats);

  const desiredCap = Number(
    (ents.storyQuotaPerMonth != null ? ents.storyQuotaPerMonth : defaultCapFromPackageKey(pkg.packageKey)) || 0
  );

  const planDisplay = pkg.displayName || "Free Plan";
  const emailLower = (email || "").trim().toLowerCase();
  const periodStartMs = sub.current_period_start ? sub.current_period_start * 1000 : null;
  let   periodEndMs   = computePeriodEndMs(sub, price);
  const customerId = typeof sub.customer === "string" ? sub.customer : (sub.customer || {}).id || null;

  await db.runTransaction(async (t) => {
    const ref = db.doc(`users/${uid}`);
    const snap = await t.get(ref);
    const u = snap.exists ? (snap.data() || {}) : {};
    const oldCap = Number(
      (u.entitlements && u.entitlements.storyQuotaPerMonth != null
        ? u.entitlements.storyQuotaPerMonth
        : (u.plan && typeof u.plan === "object" && u.plan.capStories != null
            ? u.plan.capStories
            : 0)) || 0
    );

    // don't overwrite an existing non-null end with null
    const previousEnd = u?.subscription?.currentPeriodEnd || null;
    if (!periodEndMs && previousEnd) periodEndMs = previousEnd;

    const now = new Date();
    const ym = now.toISOString().slice(0, 7);
    const write = {
      email: email || u.email || null,
      emailLower: emailLower || u.emailLower || null,
      plan: planDisplay,
      subscription: {
        id: sub.id,
        packageKey: pkg.packageKey,
        packageKind: pkg.packageKind,
        displayName: pkg.displayName,
        status: sub.status,
        billingInterval: pkg.billingInterval,
        currentPeriodStart: periodStartMs,
        currentPeriodEnd: periodEndMs, // ← fallback + safe
        seats: pkg.seats,
        stripe: {
          customerId,
          subscriptionId: sub.id,
          priceId: price?.id || null,
          productId: typeof price?.product === "string" ? price.product : product?.id || null,
          priceLookupKey: price?.lookup_key || null,
        }
      },
      entitlements: {
        ...(u.entitlements || {}),
        ...ents,
        storyQuotaPerMonth: desiredCap,
      },
      stripeCustomerId: customerId || u.stripeCustomerId || null,
      planUpdatedAt: FieldValue.serverTimestamp(),
    };
    if (desiredCap > oldCap) {
      write.usageMonth = ym;
      write.usageUsed = 0;
    }
    t.set(ref, write, { merge: true });
  });

  if (customerId) {
    await db.doc(`stripe_customers/${customerId}`).set(
      {
        uid,
        emailLower,
        lastPackage: pkg,
        lastEntitlements: { ...ents, storyQuotaPerMonth: desiredCap },
        at: FieldValue.serverTimestamp(),
      },
      { merge: true }
    );
  }
}

// Mirror org subscription summary back to all admins for that org
async function mirrorOrgSubscriptionToAdmins(orgId, summary) {
  const q = await db.collection("users")
    .where("orgId", "==", orgId)
    .where("role", "in", ["school_admin", "admin"])
    .limit(50)
    .get();

  const batch = db.bulkWriter();
  q.forEach((docSnap) => {
    const ref = docSnap.ref;
    batch.set(ref, {
      subscription: {
        displayName: summary.displayName || null,
        billingInterval: summary.billingInterval || null,
        currentPeriodStart: summary.currentPeriodStart || null,
        currentPeriodEnd: summary.currentPeriodEnd || null,
        status: summary.status || null,
        id: summary.stripe?.subscriptionId || null,
        seats: { students: Number(summary.seatsStudents || 0), family: 0 },
        stripe: summary.stripe || {},
      },
      plan: summary.displayName || "School Plan",
      planUpdatedAt: FieldValue.serverTimestamp(),
    }, { merge: true });
  });
  await batch.close();
}

async function writeOrgSubscription(orgId, sub) {
  const stripe = getStripe();
  if(await require('./funded-subscription').preserveUnfundedStatus(db,{orgId},sub,stripe))return;
  const item = sub.items.data[0];
  const price = item?.price || null;
  const product =
    typeof price?.product === "object"
      ? price.product
      : price?.product
        ? await stripe.products.retrieve(String(price.product))
        : null;

  const qty = item?.quantity || 1;
  const pkg = derivePackage(price, product, qty);
  const inferredSeats = inferSeatsFromPackageKey(pkg.packageKey);
  if (!pkg.seats?.students || pkg.seats.students <= 0) {
    pkg.seats = { ...(pkg.seats || {}), students: inferredSeats };
  }
  const meta = { ...(product?.metadata || {}), ...(price?.metadata || {}) };

  // Students seats: prefer metadata, else infer from key
  let studentsSeats =
    Number(meta.seats_students || 0) +
    Number(meta.seats_students_per_unit || 0) * Number(qty || 1);
  if (!studentsSeats) {
    studentsSeats = inferStudentsFromPackageKey(pkg.packageKey);
  }

  // Per-student cap (optional)
  const perStudentCap =
    Number(meta.per_student_cap || meta.perStudentCap || 0) ||
    Number(meta.story_quota_month || 0) ||
    defaultCapFromPackageKey(pkg.packageKey);

  const periodStartMs = sub.current_period_start ? sub.current_period_start * 1000 : null;
  let   periodEndMs   = computePeriodEndMs(sub, price);

  const customerId =
    typeof sub.customer === "string" ? sub.customer : (sub.customer || {}).id || null;

  // Build payload with fallback end date
  const payload = {
    package: {
      packageKey: pkg.packageKey,
      displayName: pkg.displayName,
      students: Number(pkg.seats.students || inferredSeats || 0),
      perStudentCap: Number(perStudentCap || 0),
      billing: pkg.billingInterval,
      currentPeriodStart: periodStartMs,
      currentPeriodEnd: periodEndMs,
    },
    subscription: {
      id: sub.id,
      status: sub.status,
      displayName: pkg.displayName,
      billingInterval: pkg.billingInterval,
      currentPeriodStart: periodStartMs,
      currentPeriodEnd: periodEndMs,
      stripe: {
        customerId,
        subscriptionId: sub.id,
        priceId: price?.id || null,
        productId: typeof price?.product === "string" ? price.product : product?.id || null,
        priceLookupKey: price?.lookup_key || null,
      }
    },
    planUpdatedAt: FieldValue.serverTimestamp(),
  };

  // Write to orgs and schools safely (no clobbering)
  await safeMerge(`orgs/${orgId}`, payload);
  await safeMerge(`schools/${orgId}`, payload);

  // customer → org mapping
  if (customerId) {
    await db.doc(`stripe_customers/${customerId}`).set(
      { orgId, lastPackage: { ...pkg, seats: { students: studentsSeats } }, at: FieldValue.serverTimestamp() },
      { merge: true }
    );
  }

  // Mirror summary back to admin users so dashboards reading users/{uid} still work
  await mirrorOrgSubscriptionToAdmins(orgId, {
    displayName: pkg.displayName,
    billingInterval: pkg.billingInterval,
    currentPeriodStart: periodStartMs,
    currentPeriodEnd: periodEndMs,
    seatsStudents: studentsSeats,
    status: sub.status,
    stripe: {
      customerId,
      subscriptionId: sub.id,
      priceId: price?.id || null,
      productId: typeof price?.product === "string" ? price.product : product?.id || null,
      priceLookupKey: price?.lookup_key || null,
    }
  });
}

/* ======================================================================
   1) Create Checkout Sessions
====================================================================== */

// Callable (older path)
exports.createCheckoutSession = onCall(
  { secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const req=request.data || {},context=request;
    if (!context.auth) throw new Error("Unauthenticated");
    const uid = context.auth.uid;

    const { priceId, quantity = 1, successUrl, cancelUrl, orgId } = req || {};
    if (!priceId || !successUrl || !cancelUrl) throw new Error("Missing params");

    const userSnap = await db.doc(`users/${uid}`).get();
    const email =
      (userSnap.exists && userSnap.data()?.email) ||
      context.auth?.token?.email ||
      null;

    const stripe = getStripe();
    const session = await stripe.checkout.sessions.create({
      mode: "subscription",
      customer_email: email || undefined,
      line_items: [{ price: priceId, quantity }],
      success_url: successUrl,
      cancel_url: cancelUrl,
      metadata: { uid, emailLower: toLower(email), orgId: orgId || "" },
      allow_promotion_codes: true,
    });

    return { url: session.url };
  }
);

const ADDON_PRICE_MAP=process.env.YSW_ADDON_PRICE_MAP?JSON.parse(process.env.YSW_ADDON_PRICE_MAP):{
  price_1SkuoYH9XJICOtRvbyvgyLdw:'extra20',price_1SkuowH9XJICOtRv6w4km2TJ:'extra100'
};

// HTTP (one-time add-ons)
exports.createCheckoutSessionHttp = onRequest(
  { secrets: [STRIPE_SECRET_KEY] },
  async (req, res) => {
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "POST,OPTIONS");
    res.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: { status: "METHOD_NOT_ALLOWED" } });

    const hdr = req.headers.authorization || req.headers.Authorization || "";
    const m = String(hdr).match(/^Bearer\s+(.+)$/i);
    if (!m) return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Login required" } });

    let uid = null;
    try {
      const decoded = await getAuth().verifyIdToken(m[1]);
      uid = decoded?.uid || null;
    } catch {
      return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Invalid token" } });
    }

    try {
      const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
      const {
        priceId,
        quantity = 1,
        successUrl = process.env.SUCCESS_URL || "http://localhost:3000/checkout/success",
        cancelUrl  = process.env.CANCEL_URL  || "http://localhost:3000/subscriptions?cancelled=1",
        metadata   = {}
      } = body;

      if (!priceId) {
        return res.status(400).json({ error: { status: "INVALID_ARGUMENT", message: "Missing priceId" } });
      }

      const authoritativeAddon=ADDON_PRICE_MAP[String(priceId)];
      if(!authoritativeAddon||Number(quantity)!==1||(metadata.addonKey&&metadata.addonKey!==authoritativeAddon))return res.status(400).json({error:{status:'INVALID_ARGUMENT',message:'Choose a valid add-on pack.'}});
      const userSnap = await db.doc(`users/${uid}`).get();
      const u = userSnap.exists ? (userSnap.data() || {}) : {};
      const customerId =
        u.stripe?.customerId ||
        u.stripeCustomerId ||
        u.subscription?.stripe?.customerId ||
        undefined;

      const stripe = getStripe();

// ✅ Stripe idempotency for add-ons
const idemBase = [
  "addon_checkout_v1",
  uid,
  String(priceId),
  String(quantity || 1),
  String(successUrl || ""),
  String(cancelUrl || ""),
  sha256(stableJson(metadata)),
].join("|");

const idempotencyKey = sha256(idemBase);

const session = await stripe.checkout.sessions.create(
  {
    mode: "payment",
    line_items: [{ price: String(priceId), quantity: Number(quantity || 1) }],
    success_url: String(successUrl),
    cancel_url: String(cancelUrl),
    customer: customerId,                 // keep your existing customer binding
    client_reference_id: uid,
    metadata: { ...metadata, firebaseUid: uid, uid, addonKey:authoritativeAddon },
    allow_promotion_codes: true,
  },
  { idempotencyKey }
);

return res.json({ url: session.url });

    } catch (e) {
      return res.status(500).json({ error: { status: "INTERNAL", message: String(e?.message || e) } });
    }
  }
);

// HTTP (subscriptions; preferred for new purchases)
exports.createSubscriptionCheckoutSessionHttp = onRequest(
  { secrets: [STRIPE_SECRET_KEY] },
  async (req, res) => {
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "POST,OPTIONS");
    res.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: { status: "METHOD_NOT_ALLOWED" } });

    const hdr = req.headers.authorization || req.headers.Authorization || "";
    const m = String(hdr).match(/^Bearer\s+(.+)$/i);
    if (!m) return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Login required" } });

    let uid = null;
    let email = null;
    try {
      const decoded = await getAuth().verifyIdToken(m[1]);
      uid = decoded?.uid || null;
      email = decoded?.email || null;
    } catch {
      return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Invalid token" } });
    }

    try {
      const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
      const { priceId, quantity = 1, successUrl, cancelUrl, metadata = {}, trialPeriodDays } = body;
      if (!priceId) return res.status(400).json({ error: { status: "INVALID_ARGUMENT", message: "priceId required" } });

      const userSnap = await db.doc(`users/${uid}`).get();
      const u = userSnap.exists ? (userSnap.data() || {}) : {};
      const knownCustomerId =
        u.stripe?.customerId || u.stripeCustomerId || u.subscription?.stripe?.customerId || undefined;

      const stripe = getStripe();

      const requestedOrgId = metadata.orgId || metadata.schoolId || body.orgId || body.schoolId || null;
      const checkoutMetadata = { ...metadata, uid, kind: "subscription", ...(requestedOrgId ? { orgId: requestedOrgId } : {}) };
      const params = {
        mode: "subscription",
        line_items: [{ price: String(priceId), quantity: Number(quantity || 1) }],
        success_url: String(successUrl || process.env.SUCCESS_URL || "http://localhost:3000/checkout/success") + "?session_id={CHECKOUT_SESSION_ID}",
        cancel_url: String(cancelUrl || process.env.CANCEL_URL || "http://localhost:3000/subscriptions"),
        customer: knownCustomerId,
        customer_email: knownCustomerId ? undefined : (email || undefined),
        client_reference_id: uid,
        metadata: checkoutMetadata,
        allow_promotion_codes: true,
      };

      if (Number.isInteger(trialPeriodDays) && trialPeriodDays > 0) {
        params.subscription_data = { trial_period_days: trialPeriodDays, metadata: checkoutMetadata };
      }

      // ✅ Stripe idempotency key (prevents duplicate sessions/charges if client retries)
const idemBase = [
  "sub_checkout_v1",
  uid,
  String(priceId),
  String(quantity || 1),
  // include where they intended to land, to avoid collisions across environments
  String(successUrl || process.env.SUCCESS_URL || ""),
  String(cancelUrl || process.env.CANCEL_URL || ""),
  // include metadata in a stable way
  sha256(stableJson(checkoutMetadata)),
].join("|");

// Stripe recommends <= 255 chars; we hash it down
const idempotencyKey = sha256(idemBase);

const session = await stripe.checkout.sessions.create(
  params,
  { idempotencyKey }
);

return res.json({ url: session.url });

    } catch (e) {
      return res.status(500).json({ error: { status: "INTERNAL", message: String(e?.message || e) } });
    }
  }
);

// helper: credit add-on tokens to user (for one-time payments)
async function creditAddonToUser(uid, addonKey, eventId) {
  const units = addonKey === "extra20" ? 20
              : addonKey === "extra100" ? 100
              : 0;
  if (!uid || !units) return;

  const purchasedAt = new Date();
  await db.runTransaction(async (t) => {
    const creditRef=db.doc(`addonCreditEvents/${eventId}`);
    if((await t.get(creditRef)).exists)return;
    const ref = db.doc(`users/${uid}`);
    const snap = await t.get(ref);
    const u = snap.exists ? (snap.data() || {}) : {};

    // expiresAt = end of current billing period if available, else +30 days
    let expiresAt = null;
    const rawEnd = u?.subscription?.currentPeriodEnd || u?.plan?.currentPeriodEnd || null;
    if (rawEnd) {
      const ms = rawEnd?._seconds ? rawEnd._seconds * 1000
               : typeof rawEnd === "number" ? (rawEnd > 1e12 ? rawEnd : rawEnd * 1000)
               : (new Date(rawEnd)).getTime();
      if (Number.isFinite(ms)) expiresAt = new Date(ms);
    }
    if (!expiresAt) {
      const d = new Date();
      d.setDate(d.getDate() + 30);
      expiresAt = d;
    }

    const addons = Array.isArray(u.addons) ? [...u.addons] : [];
    addons.push({ key: addonKey, remaining: units, purchasedAt, expiresAt });

    t.set(ref, { addons, lastAddonAt: FieldValue.serverTimestamp() }, { merge: true });
    t.create(creditRef,{uid,eventId,units,createdAt:FieldValue.serverTimestamp()});
  });
}

/* ======================================================================
   2) Webhook (idempotent + shallow expansions)
====================================================================== */

exports.stripeWebhook = onRequest(
  { secrets: [STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET], maxInstances: 1 },
  async (req, res) => {
    if (req.method !== "POST") return res.status(405).send("Method Not Allowed");

    const stripe = getStripe();
    let event;
    try {
      const sig = req.header("stripe-signature");
      const secret = STRIPE_WEBHOOK_SECRET.value() || process.env.STRIPE_WEBHOOK_SECRET;
      if (!secret) throw new Error("Missing STRIPE_WEBHOOK_SECRET");
      event = stripe.webhooks.constructEvent(req.rawBody, sig, secret);
    } catch (err) {
      console.error("[WEBHOOK] Bad signature:", err?.message || err);
      return res.status(400).send(`Bad signature: ${err?.message || String(err)}`);
    }

    const handledRef = db.doc(`stripe_events/${event.id}`);
    const claim=await db.runTransaction(async tx=>{const snap=await tx.get(handledRef),r=snap.data()||{};if(r.done)return 'done';if(r.leaseUntil>Date.now())return 'busy';tx.set(handledRef,{leaseUntil:Date.now()+120000},{merge:true});return 'claimed';});
    if(claim==='done')return res.status(200).send('Already handled');
    if(claim==='busy')return res.status(503).send('Event is processing; retry later');
    await handledRef.set(
      { at: FieldValue.serverTimestamp(), type: event.type, done: false },
      { merge: true }
    );


 async function maybeRealignAndWriteForOrg(orgId, subObj) {
  const orgSnap = await db.doc(`orgs/${orgId}`).get().catch(() => null);
  const schSnap = await db.doc(`schools/${orgId}`).get().catch(() => null);
  const prev = (orgSnap?.exists ? orgSnap.data() : null) || (schSnap?.exists ? schSnap.data() : null) || {};
  const prevEndMs = toMs(prev?.subscription?.currentPeriodEnd || prev?.package?.currentPeriodEnd);
  const startMs   = subObj.current_period_start ? subObj.current_period_start * 1000 : null;

  if (shouldRealignAnchor(prevEndMs, startMs)) {
    const s = getStripe();
    const updated = await s.subscriptions.update(subObj.id, {
      billing_cycle_anchor: "now",
      proration_behavior: "none",
      expand: ["items.data.price"],
    });
    await writeOrgSubscription(orgId, updated);
  } else {
    await writeOrgSubscription(orgId, subObj);
  }
}

async function maybeRealignAndWriteForUser(uId, subObj, emailAddr) {
  const userSnap = await db.doc(`users/${uId}`).get().catch(() => null);
  const u = userSnap?.exists ? (userSnap.data() || {}) : {};
  const prevEndMs = toMs(u?.subscription?.currentPeriodEnd || u?.plan?.currentPeriodEnd);
  const startMs   = subObj.current_period_start ? subObj.current_period_start * 1000 : null;

  if (shouldRealignAnchor(prevEndMs, startMs)) {
    const s = getStripe();
    const updated = await s.subscriptions.update(subObj.id, {
      billing_cycle_anchor: "now",
      proration_behavior: "none",
      expand: ["items.data.price"],
    });
    await writeUserSubscription(uId, emailAddr, updated);
  } else {
    await writeUserSubscription(uId, emailAddr, subObj);
  }
}


    try {
      if (event.type === "checkout.session.completed" || event.type === "checkout.session.async_payment_succeeded") {
        const s = event.data.object;

        // Re-fetch session with shallow expand
        const session = await stripe.checkout.sessions.retrieve(s.id, { expand: ["subscription"] });

        // ONE-TIME TOP-UPS
        if (session.mode === "payment") {
          const uid =
            session.client_reference_id ||
            session.metadata?.firebaseUid ||
            session.metadata?.uid ||
            null;
          if(session.payment_status!=='paid'){await handledRef.set({done:true,warn:'payment-not-settled'},{merge:true});return res.status(200).send('Payment not settled');}
          const lines=await stripe.checkout.sessions.listLineItems(session.id,{limit:2});
          const line=lines.data?.[0],addonKey=ADDON_PRICE_MAP[line?.price?.id]||'';
          if(lines.data?.length!==1||Number(line.quantity)!==1||!addonKey)throw new Error('Unknown add-on price/quantity; reconcile payment.');

          if (!uid || !addonKey) {
            console.warn("[WEBHOOK] payment mode but missing uid/addonKey", { uid, addonKey });
            await handledRef.set({ done: true, warn: "missing-addon-meta" }, { merge: true });
            return res.status(200).send("ok");
          }

          try {
            await creditAddonToUser(uid, addonKey,session.id);
            await handledRef.set({ done: true, scope: "addon" }, { merge: true });
            return res.status(200).send("ok");
          } catch (err) {
            console.error("[WEBHOOK] Add-on credit failed:", err);
            await handledRef.set(
              { done: false, scope: "addon", error: String(err?.message || err) },
              { merge: true }
            );
            return res.status(500).send("addon credit failed");
          }
        }

        // SUBSCRIPTIONS
        let sub = session.subscription;
        if (typeof sub === "string" && sub) {
          sub = await stripe.subscriptions.retrieve(sub, { expand: ["items.data.price"] });
        }

        if (!sub || !sub.items?.data?.length) {
          console.error("[WEBHOOK] Missing subscription items; cannot write user/org. session:", s.id);
          await handledRef.set({ done: true, warn: "no-sub-items" }, { merge: true });
          return res.status(200).send("ok");
        }

        const uid = session.client_reference_id || session.metadata?.uid || null;
        const orgIdOnSession = session.metadata?.orgId || "";
        const email = session.customer_details?.email || null;

  

if (orgIdOnSession) {
  const owner=(await db.doc(`users/${uid}`).get()).data()||{};
  if(orgIdOnSession!==uid&&!(owner.role==='school_admin'&&(owner.orgId||owner.schoolId)===orgIdOnSession))throw new Error('Subscription school ownership mismatch');
  await maybeRealignAndWriteForOrg(orgIdOnSession, sub);
} else if (uid) {
  await maybeRealignAndWriteForUser(uid, sub, email);
} else if (email) {
  const q = await db.collection("users")
    .where("emailLower", "==", toLower(email))
    .limit(1).get();
  if (!q.empty) {
    await maybeRealignAndWriteForUser(q.docs[0].id, sub, email);
  } else {
    console.warn("[WEBHOOK] No user by emailLower; skipping write", email);
  }
}

} // <-- CLOSES: if (event.type === "checkout.session.completed")


// ----------------------------------------------------------------------
// NEW: invoice events (failed/paid) -> re-fetch subscription + write status
// Place this AFTER checkout.session.completed handler and BEFORE
// customer.subscription.updated/deleted handler.
// ----------------------------------------------------------------------
if (event.type === "invoice.payment_failed" || event.type === "invoice.paid" || event.type === "invoice.payment_succeeded") {
  const invoice = event.data.object;

  // invoice.subscription can be string or null
  const subId = typeof invoice.subscription === "string"
    ? invoice.subscription
    : invoice.subscription?.id || null;

  // invoice.customer can be string or object
  const customerId = (typeof invoice.customer === "string"
    ? invoice.customer
    : invoice.customer?.id) || "";

  // If we don't have a subscription id, there's nothing to refresh
  if (!subId) {
    console.warn("[WEBHOOK] invoice event missing subscription id:", event.type, event.id);
  } else {
    // Pull the full subscription so we get the correct current status + period dates
    const stripe = getStripe();
    let fullSub = null;

    try {
      fullSub = await stripe.subscriptions.retrieve(subId, { expand: ["items.data.price"] });
    } catch (e) {
      console.warn("[WEBHOOK] Could not retrieve subscription for invoice event:", subId, e?.message || e);
    }

    if (fullSub) {
      // Resolve mapping via stripe_customers first (fast + consistent with your code)
      let target = null;
      if (customerId) {
        const map = await db.doc(`stripe_customers/${customerId}`).get().catch(() => null);
        if (map?.exists) target = map.data() || {};
      }

      // Use the same write paths you already use elsewhere
      if (target?.orgId) {
        await maybeRealignAndWriteForOrg(target.orgId, fullSub);
      } else if (target?.uid) {
        await maybeRealignAndWriteForUser(target.uid, fullSub, null);
      } else {
        // Fallback scan (same as your subscription.updated fallback)
        const byOrg = await db.collection("orgs")
          .where("subscription.stripe.customerId", "==", customerId)
          .limit(1)
          .get();

        if (!byOrg.empty) {
          const orgId = byOrg.docs[0].id;
          await maybeRealignAndWriteForOrg(orgId, fullSub);
          await db.doc(`stripe_customers/${customerId}`).set({ orgId }, { merge: true });
        } else {
          const bySchool = await db.collection("schools")
            .where("subscription.stripe.customerId", "==", customerId)
            .limit(1)
            .get();

          if (!bySchool.empty) {
            const orgId = bySchool.docs[0].id;
            await maybeRealignAndWriteForOrg(orgId, fullSub);
            await db.doc(`stripe_customers/${customerId}`).set({ orgId }, { merge: true });
          } else {
            console.warn("[WEBHOOK] invoice event but no mapped uid/orgId for customer", customerId);
          }
        }
      }
    }
  }
}



      if (event.type === "customer.subscription.updated" || event.type === "customer.subscription.deleted") {
        const sub = event.data.object;
        const stripe = getStripe();
        const customerId = (typeof sub.customer === "string" ? sub.customer : sub.customer?.id) || "";
        let target = null;
        const map = await db.doc(`stripe_customers/${customerId}`).get();
        if (map.exists) target = map.data() || {};

        let fullSub = sub;
        if (!sub.items?.data?.[0]?.price) {
          try {
            fullSub = await stripe.subscriptions.retrieve(sub.id, { expand: ["items.data.price"] });
          } catch (e) {
            console.warn("[WEBHOOK] Could not expand sub in update; proceeding shallow");
          }
        }

        async function maybeRealignThenWrite(target, subObj) {
  if (target?.orgId) {
    await maybeRealignAndWriteForOrg(target.orgId, subObj);
  } else if (target?.uid) {
    await maybeRealignAndWriteForUser(target.uid, subObj, null); // ✅ subObj 2nd, email 3rd
  }
}

if (target?.orgId) {
  await maybeRealignAndWriteForOrg(target.orgId, fullSub);
} else if (target?.uid) {
  await maybeRealignAndWriteForUser(target.uid, fullSub, null);
} else {
  // ---- Fallback: resolve by scanning orgs/schools with that customerId
  const byOrg = await db.collection("orgs")
    .where("subscription.stripe.customerId", "==", customerId)
    .limit(1)
    .get();
  if (!byOrg.empty) {
    const orgId = byOrg.docs[0].id;
    await maybeRealignAndWriteForOrg(orgId, fullSub);
    await db.doc(`stripe_customers/${customerId}`).set({ orgId }, { merge: true });
  } else {
    const bySchool = await db.collection("schools")
      .where("subscription.stripe.customerId", "==", customerId)
      .limit(1)
      .get();
    if (!bySchool.empty) {
      const orgId = bySchool.docs[0].id;
      await maybeRealignAndWriteForOrg(orgId, fullSub);
      await db.doc(`stripe_customers/${customerId}`).set({ orgId }, { merge: true });
    } else {
      console.warn("[WEBHOOK] Update with no mapped uid/orgId for customer", customerId);
    }
  }
}
      }

      await handledRef.set({ done: true }, { merge: true });
      return res.status(200).send("ok");
    } catch (err) {
      console.error("[WEBHOOK] ERROR:", err && err.stack ? err.stack : err);
      await handledRef.set(
        { done: false, error: String(err?.message || err), lastErrorAt: FieldValue.serverTimestamp() },
        { merge: true }
      );
      return res.status(500).send("Internal error");
    }
  }
);

/* ======================================================================
   3) Billing Portal
====================================================================== */

exports.createPortalSession = onCall(
  { secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const uid = request.auth?.uid;
    if (!uid) throw new Error("UNAUTHENTICATED");

    const stripe = getStripe();
    const dbUser = await db.doc(`users/${uid}`).get();
    const user = dbUser.exists ? dbUser.data() : {};
    const role = String(user.role || "").toLowerCase();
    const schoolId = user.schoolId || user.orgId || null;

    // Resolve customer & active subscription (prefer org/school)
    let customerId = null;
    let subscriptionId = null;

    async function readSubFrom(docRef) {
      const snap = await docRef.get();
      if (!snap.exists) return null;
      const d = snap.data() || {};
      const cId = d?.subscription?.stripe?.customerId || d?.stripeCustomerId || null;
      const sId =
        d?.subscription?.stripe?.subscriptionId ||
        d?.subscription?.id ||
        null;
      return { cId, sId };
    }

    if ((role === "school_admin" || role === "admin") && schoolId) {
      // schools/{id}
      let r = await readSubFrom(db.doc(`schools/${schoolId}`));
      if (!r || !r.cId) {
        // orgs/{id} fallback
        r = await readSubFrom(db.doc(`orgs/${schoolId}`));
      }
      if (r) { customerId = r.cId || null; subscriptionId = r.sId || null; }
    }

    // Fallback: user-level
    if (!customerId) {
      const cId =
        user.subscription?.stripe?.customerId ||
        user.stripeCustomerId ||
        user.stripe?.customerId ||
        null;
      const sId =
        user.subscription?.stripe?.subscriptionId ||
        user.subscription?.id ||
        null;
      customerId = cId || null;
      subscriptionId = sId || null;
    }

    if (!customerId) throw new Error("No Stripe customer on file for org/user.");

    const clientReturnUrl =
      (request.data && request.data.returnUrl) ||
      process.env.PORTAL_RETURN_URL ||
      process.env.SUCCESS_URL ||
      "http://localhost:3000/billing/success";

    const sessionParams = {
      customer: customerId,
      return_url: clientReturnUrl,
    };

    // If we have an active subscription, deep-link to the “Update plan” flow.
    if (subscriptionId) {
      sessionParams.flow_data = {
        type: "subscription_update",
        subscription: subscriptionId,
      };
    }

    const session = await stripe.billingPortal.sessions.create(sessionParams);
    return { url: session.url };
  }
);

exports.createPortalSessionHttp = onRequest(
  { secrets: [STRIPE_SECRET_KEY] },
  async (req, res) => {
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
    res.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    if (req.method === "OPTIONS") return res.status(204).end();

    try {
      const hdr = req.headers.authorization || req.headers.Authorization || "";
      const m = String(hdr).match(/^Bearer\s+(.+)$/i);
      if (!m) return res.status(401).json({ error: "UNAUTHENTICATED" });

      const decoded = await getAuth().verifyIdToken(m[1]);
      const uid = decoded?.uid;
      if (!uid) return res.status(401).json({ error: "UNAUTHENTICATED" });

      const stripe = getStripe();

      const userSnap = await db.doc(`users/${uid}`).get();
      const user = userSnap.exists ? userSnap.data() : {};
      const role = String(user.role || "").toLowerCase();
      const schoolId = user.schoolId || user.orgId || null;

      let customerId = null;

      if ((role === "school_admin" || role === "admin") && schoolId) {
        const sSnap = await db.doc(`schools/${schoolId}`).get();
        const sDoc = sSnap.exists ? sSnap.data() : null;
        customerId =
          sDoc?.subscription?.stripe?.customerId ||
          sDoc?.stripeCustomerId ||
          null;

        if (!customerId) {
          const oSnap = await db.doc(`orgs/${schoolId}`).get();
          const oDoc = oSnap.exists ? oSnap.data() : null;
          customerId =
            oDoc?.subscription?.stripe?.customerId ||
            oDoc?.stripeCustomerId ||
            null;
        }
      }

      if (!customerId) {
        customerId =
          user.subscription?.stripe?.customerId ||
          user.stripeCustomerId ||
          user.stripe?.customerId ||
          null;
      }

      if (!customerId) return res.status(404).json({ error: "No Stripe customer id found" });

      // 👇 NEW: parse body and honour optional returnUrl from client
      const body =
        typeof req.body === "string"
          ? JSON.parse(req.body || "{}")
          : (req.body || {});

      const returnUrl =
        body.returnUrl ||
        process.env.PORTAL_RETURN_URL ||
        process.env.SUCCESS_URL ||
        "http://localhost:3000/billing/success";

      const session = await stripe.billingPortal.sessions.create({
        customer: customerId,
        return_url: returnUrl,
      });

      return res.json({ url: session.url });
    } catch (e) {
      return res.status(500).json({ error: String(e?.message || e) });
    }
  }
);

/* ======================================================================
   4) CHANGE SUBSCRIPTION PLAN (with proration)
====================================================================== */

async function resolveCustomerForUid(uid) {
  const userSnap = await db.doc(`users/${uid}`).get();
  const user = userSnap.exists ? userSnap.data() : {};
  const role = String(user.role || "").toLowerCase();
  const schoolId = user.schoolId || user.orgId || null;

  if ((role === "school_admin" || role === "admin") && schoolId) {
    const sSnap = await db.doc(`schools/${schoolId}`).get();
    const sDoc = sSnap.exists ? sSnap.data() : null;
    let customerId =
      sDoc?.subscription?.stripe?.customerId ||
      sDoc?.stripeCustomerId ||
      null;

    if (!customerId) {
      const oSnap = await db.doc(`orgs/${schoolId}`).get();
      const oDoc = oSnap.exists ? oSnap.data() : null;
      customerId =
        oDoc?.subscription?.stripe?.customerId ||
        oDoc?.stripeCustomerId ||
        null;
    }
    if (customerId) return { customerId, scope: "org", schoolId };
  }

  const customerId =
    user.subscription?.stripe?.customerId ||
    user.stripeCustomerId ||
    user.stripe?.customerId ||
    null;

  if (customerId) return { customerId, scope: "user", schoolId: null };

  return { customerId: null, scope: null, schoolId: null };
}

async function findActiveSubscriptionAndItem(stripe, customerId) {
  const list = await stripe.subscriptions.list({
    customer: customerId,
    status: "active",
    expand: ["data.items.data.price"],
    limit: 5,
  });
  const sub = list.data?.[0] || null;
  if (!sub) return { sub: null, item: null };
  const items = sub.items?.data || [];
  const primary = items.find(i => String(i?.metadata?.primary || "").toLowerCase() === "true");
  return { sub, item: primary || items[0] || null };
}


// ======================================================================
// 🔄 refreshSubscriptionDates (callable + optional HTTP twin)
// - Resolves the caller's active Stripe subscription
// - Writes currentPeriodStart/End + mirrors to schools/{orgId} and orgs/{orgId}
// ======================================================================

exports.refreshSubscriptionDates = onCall(
  { secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const uid = request.auth?.uid;
    if (!uid) throw new Error("UNAUTHENTICATED");

    const stripe = getStripe();

    // --- Load user doc to find org/school and any known ids
    const userRef = db.doc(`users/${uid}`);
    const userSnap = await userRef.get();
    const u = userSnap.exists ? (userSnap.data() || {}) : {};
    const orgId = u.orgId || u.schoolId || null;

    // Prefer explicit subscriptionId/customerId from user doc
    let subscriptionId =
      u.subscription?.stripe?.subscriptionId ||
      u.subscription?.id ||
      null;

    let customerId =
      u.subscription?.stripe?.customerId ||
      u.stripeCustomerId ||
      u.stripe?.customerId ||
      null;

    // If caller is a school admin, try school/org docs for better ids
    async function pickFrom(path) {
      const snap = await db.doc(`${path}/${orgId}`).get();
      if (!snap.exists) return null;
      const d = snap.data() || {};
      return {
        customerId: d?.subscription?.stripe?.customerId || d?.stripeCustomerId || null,
        subscriptionId: d?.subscription?.stripe?.subscriptionId || d?.subscription?.id || null,
      };
    }

    if (orgId && (!customerId || !subscriptionId)) {
      const fromSchool = await pickFrom("schools");
      const fromOrg    = await pickFrom("orgs");
      const pick = fromSchool?.customerId ? fromSchool : fromOrg;
      if (pick) {
        customerId    = customerId    || pick.customerId || null;
        subscriptionId = subscriptionId || pick.subscriptionId || null;
      }
    }

    if (!customerId && !subscriptionId) {
      throw new Error("FAILED_PRECONDITION: No Stripe customer/subscription found.");
    }

    // --- Retrieve active subscription from Stripe
    let sub = null;
    if (subscriptionId) {
      sub = await stripe.subscriptions.retrieve(subscriptionId, { expand: ["items.data.price"] });
      if (!sub || sub.status === "canceled") sub = null;
    }
    if (!sub && customerId) {
      const list = await stripe.subscriptions.list({
        customer: customerId,
        status: "active",
        expand: ["data.items.data.price"],
        limit: 1,
      });
      sub = list.data?.[0] || null;
    }
    if (!sub) throw new Error("FAILED_PRECONDITION: No active subscription");

    // --- Compute period bounds (with safe fallback end)
    const price = sub.items?.data?.[0]?.price || null;
    const startMs = sub.current_period_start ? sub.current_period_start * 1000 : null;
    let   endMs   = computePeriodEndMs(sub, price); // uses explicit end or infers via interval

    // --- Write back to users/{uid} (merge; don’t clobber non-null end with null)
    await userRef.set({
      subscription: {
        ...(u.subscription || {}),
        id: sub.id,
        status: sub.status,
        billingInterval: price?.recurring?.interval || u.subscription?.billingInterval || null,
        currentPeriodStart: startMs,
        currentPeriodEnd: endMs,
        stripe: {
          ...(u.subscription?.stripe || {}),
          customerId: (typeof sub.customer === "string" ? sub.customer : sub.customer?.id) || customerId || null,
          subscriptionId: sub.id,
          priceId: price?.id || null,
          productId: typeof price?.product === "string" ? price.product : price?.product?.id || null,
          priceLookupKey: price?.lookup_key || null,
        },
      },
      planUpdatedAt: FieldValue.serverTimestamp(),
    }, { merge: true });

    // --- Mirror to org/school docs using safeMerge (no clobber with null)
    if (orgId) {
      const payload = {
        package: {
          ...(u.package || {}),
          currentPeriodStart: startMs,
          currentPeriodEnd: endMs,
        },
        subscription: {
          id: sub.id,
          status: sub.status,
          displayName: u.subscription?.displayName || null,
          billingInterval: price?.recurring?.interval || null,
          currentPeriodStart: startMs,
          currentPeriodEnd: endMs,
          stripe: {
            customerId: (typeof sub.customer === "string" ? sub.customer : sub.customer?.id) || customerId || null,
            subscriptionId: sub.id,
            priceId: price?.id || null,
            productId: typeof price?.product === "string" ? price.product : price?.product?.id || null,
            priceLookupKey: price?.lookup_key || null,
          },
        },
        planUpdatedAt: FieldValue.serverTimestamp(),
      };

      await safeMerge(`schools/${orgId}`, payload);
      await safeMerge(`orgs/${orgId}`, payload);
    }

    return {
      ok: true,
      subscriptionId: sub.id,
      currentPeriodStart: startMs,
      currentPeriodEnd: endMs,
      status: sub.status,
    };
  }
);

// Optional HTTP twin (handy for manual pings / CORS)
exports.refreshSubscriptionDatesHttp = onRequest(
  { secrets: [STRIPE_SECRET_KEY] },
  async (req, res) => {
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "POST,OPTIONS");
    res.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: { status: "METHOD_NOT_ALLOWED" } });

    try {
      const stripe = getStripe();
      // In production, verify the Firebase ID token to know the uid
      // (you already have helpers in index.js, but keeping this minimal here)
      return res.json({ ok: true, hint: "Use callable refreshSubscriptionDates from the client." });
    } catch (e) {
      return res.status(500).json({ error: { status: "INTERNAL", message: String(e?.message || e) } });
    }
  }
);


exports.changeSubscriptionPlan = onCall(
  { secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const uid = request.auth?.uid;
    if (!uid) throw new Error("UNAUTHENTICATED");

    const priceId = String(request.data?.priceId || "").trim();
    const prorationBehavior = String(request.data?.prorationBehavior || "create_prorations");

    if (!priceId) throw new Error("INVALID_ARGUMENT: priceId required");

    try {
      const stripe = getStripe();
      const { customerId, scope, schoolId } = await resolveCustomerForUid(uid);
      if (!customerId) throw new Error("FAILED_PRECONDITION: No Stripe customer for this account");

      const price = await stripe.prices.retrieve(priceId);
      if (!price || price.type !== "recurring" || price.active !== true) {
        throw new Error("FAILED_PRECONDITION: Invalid or inactive recurring price");
      }

      const { sub, item } = await findActiveSubscriptionAndItem(stripe, customerId);
      if (!sub || !item) throw new Error("FAILED_PRECONDITION: No active subscription to change");

      const updated = await stripe.subscriptions.update(sub.id, {
        items: [{ id: item.id, price: priceId }],
        proration_behavior: prorationBehavior,
        expand: ["items.data.price"],
      });

      if (scope === "org" && schoolId) {
        await writeOrgSubscription(schoolId, updated);
      } else {
        await writeUserSubscription(uid, null, updated);
      }

      return {
        ok: true,
        subscriptionId: updated.id,
        priceId: item.price?.id || priceId,
        currentPeriodEnd: updated.current_period_end ? updated.current_period_end * 1000 : null,
      };
    } catch (e) {
      console.error("[changeSubscriptionPlan] error:", e?.message || e);
      throw new Error(e?.message || "INTERNAL");
    }
  }
);

exports.changeSubscriptionPlanHttp = onRequest(
  { secrets: [STRIPE_SECRET_KEY] },
  async (req, res) => {
    res.set("Access-Control-Allow-Origin", "*");
    res.set("Access-Control-Allow-Methods", "POST,OPTIONS");
    res.set("Access-Control-Allow-Headers", "Authorization, Content-Type");
    if (req.method === "OPTIONS") return res.status(204).end();
    if (req.method !== "POST") return res.status(405).json({ error: { status: "METHOD_NOT_ALLOWED" } });

    const hdr = req.headers.authorization || req.headers.Authorization || "";
    const theMatch = String(hdr).match(/^Bearer\s+(.+)$/i);
    if (!theMatch) return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Login required" } });

    let uid = null;
    try {
      const decoded = await getAuth().verifyIdToken(theMatch[1]);
      uid = decoded?.uid || null;
    } catch {
      return res.status(401).json({ error: { status: "UNAUTHENTICATED", message: "Invalid token" } });
    }

    try {
      const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : (req.body || {});
      const priceId = String(body?.priceId || "").trim();
      const prorationBehavior = String(body?.prorationBehavior || "create_prorations");

      if (!priceId) {
        return res.status(400).json({ error: { status: "INVALID_ARGUMENT", message: "priceId required" } });
      }

      const stripe = getStripe();
      const { customerId, scope, schoolId } = await resolveCustomerForUid(uid);
      if (!customerId) {
        return res.status(400).json({ error: { status: "FAILED_PRECONDITION", message: "No Stripe customer for this account" } });
      }

      const price = await stripe.prices.retrieve(priceId);
      if (!price || price.type !== "recurring" || price.active !== true) {
        return res.status(400).json({ error: { status: "FAILED_PRECONDITION", message: "Invalid or inactive recurring price" } });
      }

      const { sub, item } = await findActiveSubscriptionAndItem(stripe, customerId);
      if (!sub || !item) {
        return res.status(400).json({ error: { status: "FAILED_PRECONDITION", message: "No active subscription to change" } });
      }

      const updated = await stripe.subscriptions.update(sub.id, {
        items: [{ id: item.id, price: priceId }],
        proration_behavior: prorationBehavior,
        expand: ["items.data.price"],
      });

      if (scope === "org" && schoolId) {
        await writeOrgSubscription(schoolId, updated);
      } else {
        await writeUserSubscription(uid, null, updated);
      }

      return res.json({
        ok: true,
        subscriptionId: updated.id,
        priceId: item.price?.id || priceId,
        currentPeriodEnd: updated.current_period_end ? updated.current_period_end * 1000 : null,
      });
    } catch (e) {
      console.error("[changeSubscriptionPlanHttp] error:", e);
      return res.status(500).json({ error: { status: "INTERNAL", message: String(e?.message || e) } });
    }
  }
);
