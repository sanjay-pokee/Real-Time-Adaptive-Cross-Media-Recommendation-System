import { useEffect, useRef, useState } from 'react';
import { getRecommendations } from '../api/client';

const EMPTY = { status: 'idle', key: '', query: '', results: [], corrected: null, notice: null, advisory: null, elapsed: null, error: null };
// Dragging a slider passes through many values; only the one it rests on is searched.
const SETTLE_MS = 300;

/**
 * Runs `request` whenever it changes, and answers with the newest one only.
 *
 * While a changed filter is being searched the previous results stay, marked
 * `refreshing`; a different question starts from an empty page.
 */
export function useSearch(request) {
  const [answer, setAnswer] = useState(EMPTY);
  const [attempt, setAttempt] = useState(0);
  const key = request ? `${JSON.stringify(request)}|${attempt}` : '';
  const asked = useRef('');

  useEffect(() => {
    if (!key) {
      asked.current = '';
      return undefined;
    }
    const wanted = JSON.parse(key.slice(0, key.lastIndexOf('|')));
    let current = true;
    const delay = asked.current === wanted.query ? SETTLE_MS : 0;
    const timer = setTimeout(async () => {
      asked.current = wanted.query;
      const started = performance.now();
      const base = { ...EMPTY, key, query: wanted.query };
      try {
        const data = await getRecommendations(wanted);
        if (!current) return;
        setAnswer({
          ...base,
          status: 'ready',
          results: data.results || [],
          corrected: data.corrected_query || null,
          notice: data.notice || null,
          advisory: data.advisory || null,
          elapsed: Math.round(performance.now() - started),
        });
      } catch (error) {
        if (current) setAnswer({ ...base, status: 'error', error: error?.response?.data?.detail || error.message || 'Unknown error' });
      }
    }, delay);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [key]);

  const retry = () => setAttempt((value) => value + 1);
  if (!request) return { ...EMPTY, retry };
  if (answer.key === key) return { ...answer, refreshing: false, retry };
  if (answer.query === request.query && answer.status === 'ready') return { ...answer, refreshing: true, retry };
  return { ...EMPTY, status: 'loading', query: request.query, retry };
}
