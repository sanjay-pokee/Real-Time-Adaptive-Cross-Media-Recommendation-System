import { useEffect, useState } from 'react';
import { getCredits, getPerson, getStudio, getWatchOptions } from '../api/client';
import { tmdbWatchUrl } from './openLinks';

const answers = new Map();
const settled = new Map();
const NOTHING = {};

function askOnce(key, ask) {
  if (!answers.has(key)) {
    answers.set(key, ask().then((answer) => {
      settled.set(key, answer);
      return answer;
    }).catch(() => {
      // Forgotten, so opening the page again asks again.
      answers.delete(key);
      return { failed: true };
    }));
  }
  return answers.get(key);
}

/** null while loading, then the answer, or `{ failed: true }`. */
function useAnswer(key, ask) {
  const [found, setFound] = useState({ key: null, answer: null });
  useEffect(() => {
    if (!key) return undefined;
    let current = true;
    askOnce(key, ask).then((answer) => { if (current) setFound({ key, answer }); });
    return () => { current = false; };
    // `ask` is a new function on every render and always asks for `key`.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  // Known from before: shown in the first paint, so a page returned to keeps its height and its scroll.
  return settled.get(key) || (found.key === key ? found.answer : null);
}

/** Where to watch, facts, cast, trailer and lettering for a film or show; `{}` for anything else. */
export function lookUpWatch(item) {
  return tmdbWatchUrl(item) ? askOnce(item.global_id, () => getWatchOptions(item.global_id)) : Promise.resolve({});
}

export function useWatch(item) {
  const answer = useAnswer(item && tmdbWatchUrl(item) ? item.global_id : '', () => getWatchOptions(item.global_id));
  return item && !tmdbWatchUrl(item) ? NOTHING : answer;
}

const HAS_MAKERS = new Set(['book', 'music', 'finance']);

/** The authors of a book or the musicians on a song. */
export function useCredits(item) {
  const wanted = HAS_MAKERS.has(item.content_type) && (item.content_type === 'music' || item.global_id.includes(':openlibrary_api:'));
  return useAnswer(wanted ? `credits|${item.global_id}` : '', () => getCredits(item.global_id));
}

// Both list titles, so the answer depends on who is asking.
export function usePerson(ref, { age, safeMode }) {
  return useAnswer(ref && `person|${ref}|${age}|${safeMode}`, () => getPerson(ref, { age, safeMode }));
}

export function useStudio(ref, { age, safeMode }) {
  return useAnswer(ref && `studio|${ref}|${age}|${safeMode}`, () => getStudio(ref, { age, safeMode }));
}
