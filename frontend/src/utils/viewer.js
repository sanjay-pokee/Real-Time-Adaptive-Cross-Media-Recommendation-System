/**
 * What this browser remembers about the person using it: their age, asked once,
 * and what they searched for. Kept per signed-in account; every demo profile
 * shares one entry, because it is the same person trying each of them.
 */
const AGE_KEY = 'nexus_viewer_age';
const RECENT_KEY = 'nexus_recent_searches';
const MAX_RECENT = 8;

export function viewerKey(user) {
  return user?.authType === 'account' ? user.id : 'demo';
}

function readAll(key) {
  try {
    const saved = JSON.parse(window.localStorage.getItem(key) || '{}');
    return saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
}

function write(key, viewer, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify({ ...readAll(key), [viewer]: value }));
  } catch {
    /* storage unavailable: it still holds for this visit, and is asked again next time */
  }
}

/** { age, safeMode } as answered, or null when this viewer has not been asked. `age: null` means they skipped. */
export function readAudience(viewer) {
  const saved = readAll(AGE_KEY)[viewer];
  if (!saved || typeof saved !== 'object') return null;
  const age = Number.isFinite(saved.age) ? Math.min(120, Math.max(0, Math.round(saved.age))) : null;
  return { age, safeMode: saved.safeMode === true };
}

export function saveAudience(viewer, { age, safeMode }) {
  write(AGE_KEY, viewer, { age, safeMode });
}

export function readRecent(viewer) {
  const saved = readAll(RECENT_KEY)[viewer];
  return Array.isArray(saved) ? saved.filter((entry) => typeof entry === 'string').slice(0, MAX_RECENT) : [];
}

const same = (a, b) => a.trim().toLowerCase() === b.trim().toLowerCase();

export function addRecent(viewer, query) {
  const next = [query, ...readRecent(viewer).filter((entry) => !same(entry, query))].slice(0, MAX_RECENT);
  write(RECENT_KEY, viewer, next);
  return next;
}

export function removeRecent(viewer, query) {
  const next = query === undefined ? [] : readRecent(viewer).filter((entry) => !same(entry, query));
  write(RECENT_KEY, viewer, next);
  return next;
}
