/**
 * Static demo backend, used when the frontend is built with VITE_DEMO=1.
 *
 * The hosted demo has no API server, so it answers from demo-snapshot.json:
 * real /recommend and /recommend/item responses recorded from the live backend
 * for every demo profile and every query chip, plus a set of free-text queries.
 * Anything not recorded falls back to recorded results for the same query
 * re-filtered for the requested scope, then, for a title, to that title and the
 * engine's recorded "more like this" for it, then to a keyword match over every
 * item in the snapshot - with the same age/domain eligibility rules the backend uses.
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
/** Without accents too, so "pokemon" finds "Pokémon". */
const plain = (text) => norm(text).normalize('NFKD').replace(/[\u0300-\u036f]/g, '');

/** As in backend/suggest.py: 0 the whole name, 1 its start, 2 the start of a word in it, 3 anywhere. */
function closeness(text, query) {
  if (text === query) return 0;
  if (text.startsWith(query)) return 1;
  return text.includes(` ${query}`) ? 2 : 3;
}

// Popularity is only comparable within a type. Most people naming a title mean the film or the show.
const SCREEN = new Set(['movie', 'show']);
const bestKnown = (a, b) => Number(SCREEN.has(b.content_type)) - Number(SCREEN.has(a.content_type))
  || (Number(b.popularity) || 0) - (Number(a.popularity) || 0);

// Words that say nothing about what is being looked for.
const COMMON = new Set('a an and are as at by for from in is it its of on or that the this to with'.split(' '));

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

/** Why a title that exists is not shown, in the words of the live API (hidden_title_notice). */
function hiddenNotice(item, { age, safe_mode }, similar) {
  const limit = limitOf({ age, safe_mode });
  let why = `this profile's age is ${age}`;
  if (safe_mode) why = `safe mode is on, so results stop at ${limit}+`;
  else if (age == null) why = `no age is set for this profile, so results stop at ${limit}+. Set an age in Filters to see it`;
  return `“${item.title}” (${item.content_type}, ${item.audience_min_age}+) is hidden: ${why}.${similar ? ' Showing similar titles you can see.' : ''}`;
}

/**
 * The search is the name of a title: that title, then what the engine recorded as
 * like it. A title without a list of its own borrows the one that ranks it highest.
 */
function titleSearch(snap, query, scope) {
  const wanted = plain(query);
  const named = Object.values(snap.items)
    .filter((item) => plain(item.title) === wanted && eligible(item, { ...scope, age: 99, safe_mode: false }))
    .sort(bestKnown);
  if (!named.length) return null;
  const shown = named.filter((item) => eligible(item, scope));
  const target = shown[0] || named[0];

  let list = recordedSimilar(snap, target.global_id, null, scope)?.results;
  if (!list) {
    let best = null;
    for (const [key, entry] of Object.entries(snap.similar)) {
      const [seed, , type] = key.split('|');
      const at = type ? -1 : entry.results.findIndex((r) => r.global_id === target.global_id);
      if (at >= 0 && (!best || at < best.at)) best = { at, seed, entry };
    }
    list = best ? [{ global_id: best.seed, similar_to: target.title, match_kind: 'similar' }, ...best.entry.results] : [];
  }
  const known = new Set(shown.map((item) => item.global_id));
  // In no list at all: what shares its genres and people, as demoSimilar falls back to.
  const related = list.length ? hydrate(snap, { results: list }) : keywordSearch(snap, `${target.categories} ${target.creators}`, scope);
  const similar = related.filter((item) => {
    if (known.has(item.global_id) || item.global_id === target.global_id || !eligible(item, scope)) return false;
    known.add(item.global_id);
    return true;
  });
  return {
    results: [...shown.map((item) => ({ ...item, match_kind: 'title', score: 1 })), ...similar],
    notice: shown.length ? null : hiddenNotice(target, scope, similar.length > 0),
  };
}

function keywordSearch(snap, query, scope) {
  const words = norm(query).split(/[^a-z0-9]+/).filter((t) => t.length > 1);
  const telling = words.filter((t) => !COMMON.has(t));
  const tokens = telling.length ? telling : words;
  if (!tokens.length) return [];
  const scored = [];
  for (const item of Object.values(snap.items)) {
    if (!eligible(item, scope)) continue;
    const title = norm(item.title);
    const cats = norm(item.categories);
    const creators = norm(item.creators);
    const desc = norm(item.description);
    let score = title.includes(norm(query)) ? 3 * tokens.length : 0;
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
    .sort((a, b) => b.score - a.score || bestKnown(a.item, b.item))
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

  // 3. The name of a title.
  if (!results?.length) {
    const named = titleSearch(snap, query, scope);
    if (named) {
      results = named.results;
      recorded = { notice: named.notice };
    }
  }

  // 4. Keyword match over every item in the snapshot.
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

// ---- title, person and studio pages: small files recorded by scripts/record_demo_details.py ----

// Must match SHARDS there.
const SHARDS = { title: 128, person: 128, studio: 8 };

/** What was recorded about one title, person or studio, or null. */
async function recordedDetails(kind, ref) {
  let hash = 0;
  for (let index = 0; index < ref.length; index += 1) hash = (Math.imul(hash, 31) + ref.charCodeAt(index)) >>> 0;
  const file = await load(`demo/${kind}-${hash % SHARDS[kind]}`);
  const entry = file.entries[ref];
  return entry ? { ...entry, recorded: file.recorded } : null;
}

const fromTmdb = (path) => (path && !path.startsWith('http') ? `https://image.tmdb.org/t/p/${path}` : path || '');
const people = (entries = []) => entries.map((person) => ({ role: '', ref: '', ...person, photo_url: fromTmdb(person.photo_url) }));

export async function demoWatch(globalId) {
  const found = await recordedDetails('title', globalId);
  if (!found) return {};
  return {
    ...found,
    logo_url: fromTmdb(found.logo_url),
    groups: (found.groups || []).map((group) => ({
      ...group, providers: group.providers.map((provider) => ({ ...provider, logo_url: fromTmdb(provider.logo_url) })),
    })),
    studios: (found.studios || []).map((studio) => ({ ref: '', ...studio, logo_url: fromTmdb(studio.logo_url) })),
    made_by: people(found.made_by),
    cast: people(found.cast),
  };
}

const personOf = (person) => ({ jobs: [], links: [], bio: '', born: '', died: '', place: '', ...person, photo_url: fromTmdb(person.photo_url) });

export async function demoCredits(globalId) {
  const snap = await loadSnapshot();
  const item = snap.items[globalId];
  // A song names its musicians; whose book it is was recorded.
  const refs = item?.content_type === 'music'
    ? [...new Set(String(item.creators || '').split(',').map((name) => name.trim()).filter(Boolean))].slice(0, 3).map((name) => `artist:${name}`)
    : (await recordedDetails('title', globalId))?.people || [];
  const found = await Promise.all(refs.map((ref) => recordedDetails('person', ref)));
  return { people: found.filter(Boolean).map(personOf) };
}

/** The titles on a person's or studio's page, as backend/people.py's page_items gives them. */
async function pageItems(ids, { age, safeMode }) {
  const snap = await loadSnapshot();
  const held = ids.map((id) => snap.items[id]).filter(Boolean);
  const items = held.filter((item) => eligible(item, { age, safe_mode: safeMode }));
  return { items: items.slice(0, 60), hidden: age == null && !safeMode ? held.length - items.length : 0 };
}

export async function demoPerson(ref, viewer) {
  const found = await recordedDetails('person', ref);
  if (!found) throw new Error('This person is not in the demo.');
  return { ...personOf(found), ...(await pageItems(found.ids || [], viewer)) };
}

export async function demoStudio(ref, viewer) {
  const found = await recordedDetails('studio', ref);
  if (!found) throw new Error('This studio is not in the demo.');
  return { country: '', ...found, logo_url: fromTmdb(found.logo_url), ...(await pageItems(found.ids || [], viewer)) };
}

export async function demoSuggest(q, limit = 8, { age = null, safeMode = false, domain = null } = {}) {
  const snap = await loadSnapshot();
  // Only what this viewer may open, as /search/suggest does.
  const scope = { age, safe_mode: safeMode, domain };
  const items = Object.values(snap.items).filter((item) => eligible(item, scope));
  const needle = plain(q);
  const seen = new Set();
  const out = [];
  const push = (label, hint, kind, image_url) => {
    const key = `${kind}|${norm(label)}`;
    if (out.length >= limit || seen.has(key)) return;
    seen.add(key);
    out.push({ label, hint, kind, query: label, image_url });
  };
  const matching = Object.values(snap.items)
    .map((item) => ({ item, title: plain(item.title) }))
    .filter(({ title }) => title.includes(needle))
    .map(({ item, title }) => ({ item, near: closeness(title, needle) }))
    .sort((a, b) => a.near - b.near || bestKnown(a.item, b.item));
  const hintOf = (item) => {
    const kind = `${item.content_type.charAt(0).toUpperCase()}${item.content_type.slice(1)}`;
    const genre = String(item.categories || '').split(',')[0].trim();
    return genre ? `${kind} - ${genre}` : kind;
  };
  for (const { item } of matching) {
    if (out.length >= 5) break; // leaves room for people
    if (eligible(item, scope)) push(item.title, hintOf(item), 'title', item.image_url);
  }
  // Said only to someone who has set no age: a title kept back looks like one that is missing.
  const hidden = [];
  if (age == null && !safeMode) {
    for (const { item, near } of matching) {
      if (near > 1 || hidden.length >= 2) break;
      if (eligible(item, scope) || !eligible(item, { domain, age: 99 }) || hidden.some((h) => h.label === item.title)) continue;
      hidden.push({ label: item.title, hint: hintOf(item), kind: 'hidden', query: item.title, min_age: Number(item.audience_min_age) });
    }
  }
  for (const item of items) {
    for (const creator of String(item.creators || '').split(',')) {
      if (creator.trim() && plain(creator).includes(needle)) push(creator.trim(), 'Actor / Director', 'person');
    }
  }
  for (const item of items) {
    for (const cat of String(item.categories || '').split(',')) {
      if (cat.trim() && plain(cat).includes(needle)) push(cat.trim(), 'Category', 'category');
    }
  }
  return { q, suggestions: out, hidden };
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
