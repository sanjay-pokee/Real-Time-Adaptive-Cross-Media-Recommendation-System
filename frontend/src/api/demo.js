/**
 * Static demo backend, used when the frontend is built with VITE_DEMO=1.
 *
 * The hosted demo has no API server, so it answers from demo-snapshot.json:
 * real /recommend and /recommend/item responses recorded from the live backend
 * for every demo profile and every query chip, plus a set of free-text queries.
 * Anything not recorded falls back to recorded results for the same query
 * re-filtered for the requested scope, then to a keyword match over every item
 * in the snapshot - with the same age/domain eligibility rules the backend uses.
 */

const files = {};

function load(name) {
  // no-cache revalidates by ETag, so a redeployed snapshot is never shadowed by a stale copy.
  files[name] ??= fetch(`${import.meta.env.BASE_URL}${name}.json`, { cache: 'no-cache' }).then((res) => {
    if (!res.ok) throw new Error(`demo snapshot unavailable (${res.status})`);
    return res.json();
  }).catch((error) => {
    delete files[name]; // "Try again" asks again
    throw error;
  });
  return files[name];
}

const loadSnapshot = () => load('demo-snapshot');
// The front pages with their items, small enough not to keep the first screen waiting.
const loadFront = () => load('demo-front');

// A short pause so loading states render the way they do against the real API.
const settle = (value) => new Promise((resolve) => setTimeout(() => resolve(value), 180));

const norm = (text) => String(text || '').trim().toLowerCase();

/** Every recording of one search as [age, entry]. */
function recordingsOf(snap, user, query, domain) {
  const prefix = `${user || '*'}|${norm(query)}|${domain || ''}|`;
  return Object.entries(snap.recommend)
    .filter(([key]) => key.startsWith(prefix))
    .map(([key, entry]) => [key.slice(prefix.length), entry]);
}

/** The age limit the backend would apply; no age counts as 13. */
const limitOf = ({ age, safe_mode }) => (safe_mode ? 7 : age ?? 13);

/**
 * Of recordings made at several ages ([age or '', entry]), the one for this viewer: their own
 * age, else the highest below their limit. A higher one would hold titles they may not see.
 */
function forViewer(recordings, scope) {
  const own = String(scope.safe_mode ? 7 : scope.age ?? '');
  const exact = recordings.find(([age]) => age === own);
  if (exact) return { entry: exact[1], exact: true };
  const below = recordings.map(([age, entry]) => ({ age: age === '' ? 13 : Number(age), entry }))
    .filter(({ age }) => age <= limitOf(scope))
    .sort((a, b) => b.age - a.age)[0];
  return below && { entry: below.entry, exact: false };
}

function hydrate(snap, recorded) {
  return recorded.results.map((r) => ({ ...snap.items[r.global_id], ...r }));
}

function eligible(item, { domain, content_type, age, safe_mode }) {
  const effectiveAge = limitOf({ age, safe_mode });
  if (domain && item.domain !== domain) return false;
  if (content_type && item.content_type !== content_type) return false;
  const minAge = Number(item.audience_min_age);
  return !(Number.isFinite(minAge) && minAge > effectiveAge);
}

function advisoryFor(front, domain, results) {
  const name = domain || results[0]?.domain;
  return front.domains.domains.find((entry) => entry.name === name)?.advisory || null;
}

function keywordSearch(snap, query, scope) {
  const tokens = norm(query).split(/[^a-z0-9]+/).filter((t) => t.length > 1);
  if (!tokens.length) return [];
  const scored = [];
  for (const item of Object.values(snap.items)) {
    if (!eligible(item, scope)) continue;
    const title = norm(item.title);
    const cats = norm(item.categories);
    const creators = norm(item.creators);
    const desc = norm(item.description);
    let score = 0;
    for (const t of tokens) {
      if (title.includes(t)) score += 3;
      if (cats.includes(t)) score += 2;
      if (creators.includes(t)) score += 2;
      if (desc.includes(t)) score += 1;
    }
    if (score > 0) scored.push({ item, score });
  }
  const top = Math.max(1, ...scored.map((s) => s.score));
  return scored
    .sort((a, b) => b.score - a.score)
    .map(({ item, score }) => ({ ...item, score: score / top, match_kind: 'keyword', semantic_score: score / top }));
}

export async function demoRecommend({ query, user_id, top_k = 10, content_type = null, domain = null, age = null, safe_mode = false }) {
  const snap = await loadSnapshot();
  const scope = { domain, content_type, age, safe_mode };
  let results = null;
  let recorded = {};

  // 1. Recorded for this viewer and scope (or unpersonalised).
  const found = [user_id, null].map((user) => forViewer(recordingsOf(snap, user, query, domain), scope));
  const best = found.find((one) => one?.exact) || found.find(Boolean);
  if (best) {
    results = hydrate(snap, best.entry).filter((item) => eligible(item, scope));
    // What the live API said about this search: a typo it fixed, or a title it
    // withheld, which it words for the age it was asked with.
    recorded = { corrected_query: best.entry.corrected_query || null, notice: (best.exact && best.entry.notice) || null };
  }

  // 2. Same query recorded under another scope, re-filtered for this one.
  if (!results?.length) {
    const q = norm(query);
    const candidates = Object.entries(snap.recommend)
      .filter(([key]) => key.split('|')[1] === q)
      .sort(([a], [b]) => Number(b.startsWith(`${user_id}|`)) - Number(a.startsWith(`${user_id}|`)));
    for (const [, recorded] of candidates) {
      const filtered = hydrate(snap, recorded).filter((item) => eligible(item, scope));
      if (filtered.length) { results = filtered; break; }
    }
  }

  // 3. Keyword match over every item in the snapshot.
  if (!results?.length) results = keywordSearch(snap, query, scope);

  results = results.slice(0, top_k);
  return settle({
    query, top_k, content_type, domain,
    advisory: advisoryFor(await loadFront(), domain, results),
    ...recorded,
    results,
  });
}

// "More like this" is recorded as "<id>|<age>" for All and "<id>|<age>|<type>"
// for one type; another age's list is the fallback, re-filtered by eligible().
function recordedSimilar(snap, globalId, type, scope) {
  const recordings = Object.entries(snap.similar)
    .filter(([key]) => key.startsWith(`${globalId}|`) && (key.split('|')[2] || null) === (type || null))
    .map(([key, entry]) => [key.split('|')[1], entry]);
  return forViewer(recordings, scope)?.entry || recordings[0]?.[1];
}

export async function demoSimilar({ global_id, top_k = 10, content_type = null, domain = null, age = null, safe_mode = false }) {
  const snap = await loadSnapshot();
  const scope = { domain, content_type, age, safe_mode };
  const recorded = recordedSimilar(snap, global_id, content_type, scope);
  let results = recorded ? hydrate(snap, recorded).filter((item) => eligible(item, scope)) : [];
  // A list recorded for one type can be empty on purpose: the engine found
  // nothing close enough. Padding it with keyword matches would undo that.
  if (!results.length && !(content_type && recorded)) {
    const source = snap.items[global_id];
    results = source
      ? keywordSearch(snap, `${source.categories} ${source.creators}`, scope).filter((r) => r.global_id !== global_id)
      : [];
  }
  results = results.slice(0, top_k);
  return settle({ global_id, top_k, content_type, domain, advisory: advisoryFor(await loadFront(), domain, results), results });
}

/** The front page recorded from the live API, by type and age limit; see record_demo_snapshot.py. */
export async function demoBrowse({ type, age, safeMode }) {
  const front = await loadFront();
  loadSnapshot().catch(() => {}); // so the first search does not wait for it
  const scope = { age, safe_mode: safeMode };
  const visible = (ids) => ids.map((id) => front.items[id]).filter((item) => item && eligible(item, scope));
  const recordings = Object.entries(front.browse)
    .filter(([key]) => key.split('|')[0] === (type || ''))
    .map(([key, page]) => [key.split('|')[1], page]);
  const page = forViewer(recordings, scope)?.entry || { hero: [], rows: [] };
  return settle({
    hero: visible(page.hero),
    rows: page.rows.map((row) => ({ ...row, items: visible(row.items) })).filter((row) => row.items.length >= 5),
  });
}

// The title's lettering where recorded. Where to watch changes daily, so the page links to TMDB instead.
export async function demoWatch(globalId) {
  const snap = await loadFront();
  return snap.watch?.[globalId] || {};
}

export async function demoSuggest(q, limit = 8, { age = null, safeMode = false, domain = null } = {}) {
  const snap = await loadSnapshot();
  // Only what this viewer may open, as /search/suggest does.
  const items = Object.values(snap.items).filter((item) => eligible(item, { age, safe_mode: safeMode, domain }));
  const needle = norm(q);
  const seen = new Set();
  const out = [];
  const push = (label, hint, kind, image_url) => {
    const key = `${kind}|${norm(label)}`;
    if (out.length >= limit || seen.has(key)) return;
    seen.add(key);
    out.push({ label, hint, kind, query: label, image_url });
  };
  for (const item of items) {
    if (norm(item.title).includes(needle)) push(item.title, item.content_type, 'title', item.image_url);
  }
  for (const item of items) {
    for (const creator of String(item.creators || '').split(',')) {
      if (creator.trim() && norm(creator).includes(needle)) push(creator.trim(), 'creator', 'person');
    }
  }
  for (const item of items) {
    for (const cat of String(item.categories || '').split(',')) {
      if (cat.trim() && norm(cat).includes(needle)) push(cat.trim(), 'category', 'category');
    }
  }
  return { q, suggestions: out };
}

// Interactions live in memory for the visit; there is no server to persist them.
const interactions = new Map();
const BOOLEAN_EVENTS = new Set(['view', 'like', 'bookmark', 'skip', 'complete']);

export async function demoPostInteraction({ user_id, entity_id, event_type, event_value = 1 }) {
  const key = `${user_id}|${entity_id}`;
  const state = interactions.get(key) || {};
  if (BOOLEAN_EVENTS.has(event_type)) state[event_type] = !state[event_type];
  if (event_type === 'rating') state.rating = Number(event_value) || 0;
  interactions.set(key, state);
  return settle({ status: 'recorded', user_id, entity_id, event_type });
}

export async function demoInteractionState(userId, entityId) {
  const state = interactions.get(`${userId}|${entityId}`) || {};
  return {
    user_id: userId, entity_id: entityId,
    view: false, like: false, bookmark: false, skip: false, complete: false, rating: 0,
    ...state,
  };
}

export async function demoHealth() {
  const snap = await loadFront();
  return snap.health;
}

export async function demoDomains() {
  const snap = await loadFront();
  return snap.domains;
}
