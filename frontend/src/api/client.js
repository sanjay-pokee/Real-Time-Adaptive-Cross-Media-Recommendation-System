import axios from 'axios';
import {
  demoBrowse, demoCredits, demoDomains, demoHealth, demoInteractionState, demoLibrary, demoPerson, demoPostInteraction,
  demoRecommend, demoSimilar, demoStudio, demoSuggest, demoWatch,
} from './demo';

// `VITE_DEMO=1` builds the hosted static demo, which answers from recorded
// backend responses instead of a live API (see ./demo.js).
const DEMO = import.meta.env.VITE_DEMO === '1';

// Accounts need the live API; the static demo build offers the personas only.
export const ACCOUNTS_ENABLED = !DEMO;

// Use Vite proxy (/api → http://127.0.0.1:8000) to avoid CORS entirely.
// Falls back to direct URL if env var is set explicitly.
const BASE_URL = import.meta.env.VITE_API_BASE_URL
  ? import.meta.env.VITE_API_BASE_URL
  : '/api';

const api = axios.create({
  baseURL: BASE_URL,
  timeout: 15000,
  headers: { 'Content-Type': 'application/json' },
  // Carries the session cookie when VITE_API_BASE_URL is another origin;
  // same-origin /api requests send it anyway.
  withCredentials: true,
});

/** One readable sentence for a failed call, for showing next to a form. */
export function apiErrorMessage(error, fallback = 'Something went wrong. Try again.') {
  const detail = error?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  // FastAPI validation errors arrive as a list of { msg, loc }.
  if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg;
  if (error?.request && !error?.response) return 'Could not reach the server. Is the backend running?';
  return fallback;
}

// ---- accounts (backend/auth.py) ----

/** Returns { google_client_id } - null when Google sign-in is not set up. */
export async function getAuthConfig() {
  if (DEMO) return { google_client_id: null };
  const res = await api.get('/auth/config');
  return res.data;
}

export async function signup({ email, password, display_name }) {
  const res = await api.post('/auth/signup', { email, password, display_name });
  return res.data;
}

export async function login({ email, password }) {
  const res = await api.post('/auth/login', { email, password });
  return res.data;
}

export async function loginWithGoogle(credential) {
  const res = await api.post('/auth/google', { credential });
  return res.data;
}

export async function logout() {
  const res = await api.post('/auth/logout');
  return res.data;
}

/** The logged-in account; rejects with a 401 when the session is gone. */
export async function getMe() {
  const res = await api.get('/auth/me');
  return res.data;
}

/** Permanently deletes the logged-in account, its interactions and its taste profile. */
export async function deleteAccount() {
  const res = await api.delete('/auth/me');
  return res.data;
}

/**
 * Items a new account picks from before its first search.
 * Returns: { items: [{ global_id, content_type, title, creators, image_url, genre }] }
 */
export async function getStarterItems() {
  const res = await api.get('/onboarding/items');
  return res.data;
}

export async function checkHealth() {
  if (DEMO) return demoHealth();
  const res = await api.get('/health');
  return res.data;
}

/**
 * The domain packs this deployment serves.
 *
 * Fetched rather than hardcoded: the backend builds them from
 * config/domains.yaml, so a vertical added there shows up in the UI without a
 * frontend change. That is the whole architectural claim, so the UI should not
 * quietly contradict it by keeping its own list.
 *
 * Returns: { domains: [{ name, label, description, content_types, risk_tier,
 *            advisory }], content_types: [...] }
 */
export async function getDomains() {
  if (DEMO) return demoDomains();
  const res = await api.get('/domains');
  return res.data;
}

export async function getRecommendations({
  query,
  user_id,
  top_k = 10,
  content_type = null,
  domain = null,
  age = null,
  safe_mode = false,
  // false searches the query exactly as typed - the "Search instead for"
  // link - rather than the backend's typo-corrected version of it.
  spellcheck = true,
}) {
  if (DEMO) return demoRecommend({ query, user_id, top_k, content_type, domain, age, safe_mode });
  const res = await api.post('/recommend', {
    query, user_id, top_k, content_type, domain, age, safe_mode, spellcheck,
  });
  return res.data;
}

export async function getSimilarItems({
  global_id,
  user_id,
  top_k = 10,
  content_type = null,
  domain = null,
  age = null,
  safe_mode = false,
}) {
  if (DEMO) return demoSimilar({ global_id, user_id, top_k, content_type, domain, age, safe_mode });
  const res = await api.post('/recommend/item', {
    global_id, user_id, top_k, content_type, domain, age, safe_mode,
  });
  return res.data;
}

/**
 * The front page, or the page of one type, one language or both.
 * Returns: { hero, rows, languages: [{ code, name, titles, types }] }
 */
export async function getBrowse({ type, language, age, safeMode }) {
  if (DEMO) return demoBrowse({ type, language, age, safeMode });
  const res = await api.get('/browse', { params: { content_type: type, language, age, safe_mode: safeMode } });
  return res.data;
}

/** "Because you liked ..." rows for one person: { rows }. */
export async function getLikedRows({ userId, type, age, safeMode }) {
  if (DEMO) return { rows: [] };
  const res = await api.get(`/browse/liked/${encodeURIComponent(userId)}`, { params: { content_type: type, age, safe_mode: safeMode } });
  return res.data;
}

/**
 * A film or show beyond the catalogue: services that stream, rent or sell it in the
 * backend's country, its facts, studios and cast.
 * Returns: { country, link, groups: [{ kind, label, providers: [{ name, logo_url }] }], runtime, budget, ...,
 *            studios: [{ ref, name, logo_url }], made_by and cast: [{ ref, name, role, photo_url }] }
 */
export async function getWatchOptions(globalId) {
  if (DEMO) return demoWatch(globalId);
  const res = await api.get(`/watch/${encodeURIComponent(globalId)}`);
  return res.data;
}

/** Who wrote a book or performs a song: { people: [{ ref, name, photo_url, bio, source }] }. */
export async function getCredits(globalId) {
  if (DEMO) return demoCredits(globalId);
  const res = await api.get(`/credits/${encodeURIComponent(globalId)}`);
  return res.data;
}

/** One person and their titles this viewer may see; `hidden` counts those kept back because no age is set. */
export async function getPerson(ref, { age, safeMode }) {
  if (DEMO) return demoPerson(ref, { age, safeMode });
  const res = await api.get(`/people/${encodeURIComponent(ref)}`, { params: { age, safe_mode: safeMode } });
  return res.data;
}

/** One studio or channel, and its titles this viewer may see. */
export async function getStudio(ref, { age, safeMode }) {
  if (DEMO) return demoStudio(ref, { age, safeMode });
  const res = await api.get(`/studios/${encodeURIComponent(ref)}`, { params: { age, safe_mode: safeMode } });
  return res.data;
}

/**
 * What this person liked, saved, put off for later and finished, latest first:
 * { liked: { items, hidden }, saved, watch_later, finished }.
 */
export async function getLibrary({ userId, age, safeMode }) {
  if (DEMO) return demoLibrary({ userId, age, safeMode });
  const res = await api.get(`/library/${encodeURIComponent(userId)}`, { params: { age, safe_mode: safeMode } });
  return res.data;
}

/** `item` is for the demo, which keeps the library in the browser. */
export async function postInteraction({ user_id, entity_id, event_type, event_value = 1, context = {}, item = null }) {
  if (DEMO) return demoPostInteraction({ user_id, entity_id, event_type, event_value, item });
  const res = await api.post('/interactions', { user_id, entity_id, event_type, event_value, context });
  return res.data;
}

/**
 * Fetch the persisted interaction state for a user+entity pair.
 * Returns: { view, like, bookmark, watch_later, skip, complete, rating }
 */
export async function getUserInteractionState(userId, entityId) {
  if (DEMO) return demoInteractionState(userId, entityId);
  // entity_id can contain slashes (e.g. "movie/123") so we encode it
  const res = await api.get(`/interactions/${encodeURIComponent(userId)}/${encodeURIComponent(entityId)}`);
  return res.data;
}

/**
 * Fetch autocomplete suggestions for a partial query.
 * `audience` ({ age, safeMode, domain }) limits them to what this viewer may
 * open, under the same policy as /recommend.
 * Returns: { q, suggestions: [{ label, hint, kind, query, image_url }], hidden: [{ label, min_age }] }
 * `hidden` holds titles that match but need an age this viewer has not set.
 */
export async function getSuggestions(q, limit = 8, audience = {}) {
  if (DEMO) return demoSuggest(q, limit, audience);
  const params = { q, limit };
  if (audience.age !== null && audience.age !== undefined) params.age = audience.age;
  if (audience.safeMode) params.safe_mode = true;
  if (audience.domain) params.domain = audience.domain;
  const res = await api.get('/search/suggest', { params });
  return res.data;
}

export default api;
