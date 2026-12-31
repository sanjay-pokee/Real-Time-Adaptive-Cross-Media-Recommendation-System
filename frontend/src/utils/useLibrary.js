import { useEffect, useState } from 'react';
import { getLibrary } from '../api/client';

/** What someone liked, saved and so on: { shelves, status }. `changes` counts what they pressed since, so it asks again. */
export function useLibrary({ userId, age, safeMode, changes, enabled }) {
  const [found, setFound] = useState({ key: null, shelves: null });
  const [failed, setFailed] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const key = `${userId}|${age}|${safeMode}`;

  useEffect(() => {
    if (!enabled) return undefined;
    let current = true;
    getLibrary({ userId, age, safeMode })
      .then((shelves) => { if (current) { setFound({ key, shelves }); setFailed(null); } })
      .catch(() => { if (current) setFailed(key); });
    return () => { current = false; };
  }, [key, userId, age, safeMode, changes, enabled, attempt]);

  const shelves = found.key === key ? found.shelves : null;
  return {
    shelves,
    status: shelves ? 'ready' : failed === key ? 'error' : 'loading',
    retry: () => { setFailed(null); setAttempt((value) => value + 1); },
  };
}
