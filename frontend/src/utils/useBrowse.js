import { useEffect, useState } from 'react';
import { getBrowse, getLikedRows } from '../api/client';

// Kept for the visit, so moving between sections and back is instant.
const pages = new Map();

/** The front page, or one type's page: { hero, rows, liked, status }. */
export function useBrowse({ type, age, safeMode, userId, enabled }) {
  const [failed, setFailed] = useState(null);
  const [, setLoaded] = useState(0);
  const [liked, setLiked] = useState({ key: null, rows: [] });
  const [attempt, setAttempt] = useState(0);
  const key = `${type}|${age}|${safeMode}`;
  const likedKey = `${key}|${userId}`;

  useEffect(() => {
    if (!enabled) return undefined;
    let current = true;
    if (!pages.has(key)) {
      getBrowse({ type, age, safeMode })
        .then((data) => {
          pages.set(key, { hero: data.hero || [], rows: data.rows || [], status: 'ready' });
          if (current) setLoaded((count) => count + 1);
        })
        .catch(() => { if (current) setFailed(key); });
    }
    // Not remembered: a like made a minute ago should change it.
    getLikedRows({ type, age, safeMode, userId })
      .then((data) => { if (current) setLiked({ key: likedKey, rows: data.rows || [] }); })
      .catch(() => {});
    return () => { current = false; };
  }, [key, likedKey, type, age, safeMode, userId, enabled, attempt]);

  return {
    ...(pages.get(key) || { hero: [], rows: [], status: failed === key ? 'error' : 'loading' }),
    liked: liked.key === likedKey ? liked.rows : [],
    retry: () => { setFailed(null); setAttempt((value) => value + 1); },
  };
}
