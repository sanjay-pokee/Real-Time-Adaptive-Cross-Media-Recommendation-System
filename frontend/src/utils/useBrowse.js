import { useEffect, useState } from 'react';
import { getBrowse, getLikedRows } from '../api/client';

// Kept for the visit, so moving between sections and back is instant.
const pages = new Map();

/** The front page, or the page of one type, one language or both: { hero, rows, languages, liked, status }. */
export function useBrowse({ type, language, age, safeMode, userId, enabled }) {
  const [failed, setFailed] = useState(null);
  const [, setLoaded] = useState(0);
  const [liked, setLiked] = useState({ key: null, rows: [] });
  const [attempt, setAttempt] = useState(0);
  const key = `${type}|${language}|${age}|${safeMode}`;
  const likedKey = `${key}|${userId}`;

  useEffect(() => {
    if (!enabled) return undefined;
    let current = true;
    if (!pages.has(key)) {
      getBrowse({ type, language, age, safeMode })
        .then((data) => {
          pages.set(key, { hero: data.hero || [], rows: data.rows || [], languages: data.languages || [], status: 'ready' });
          if (current) setLoaded((count) => count + 1);
        })
        .catch(() => { if (current) setFailed(key); });
    }
    // Not remembered: a like made a minute ago should change it. A language's page is that language alone.
    if (!language) {
      getLikedRows({ type, age, safeMode, userId })
        .then((data) => { if (current) setLiked({ key: likedKey, rows: data.rows || [] }); })
        .catch(() => {});
    }
    return () => { current = false; };
  }, [key, likedKey, type, language, age, safeMode, userId, enabled, attempt]);

  return {
    ...(pages.get(key) || { hero: [], rows: [], languages: [], status: failed === key ? 'error' : 'loading' }),
    liked: liked.key === likedKey ? liked.rows : [],
    retry: () => { setFailed(null); setAttempt((value) => value + 1); },
  };
}
