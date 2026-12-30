import { useEffect, useState } from 'react';
import { getWatchOptions } from '../api/client';
import { tmdbWatchUrl } from './openLinks';

const answers = new Map();

/** Where to watch, cast, trailer and lettering for a film or show, asked for once per visit. */
export function lookUpWatch(item) {
  if (!tmdbWatchUrl(item)) return Promise.resolve({});
  const id = item.global_id;
  if (!answers.has(id)) {
    answers.set(id, getWatchOptions(id).catch(() => {
      // Forgotten, so opening the title again asks again.
      answers.delete(id);
      return { failed: true };
    }));
  }
  return answers.get(id);
}

/** null while loading, then the answer; `{}` for anything that is not a film or show. */
export function useWatch(item) {
  const [found, setFound] = useState({ id: null, answer: null });
  useEffect(() => {
    if (!item) return undefined;
    let current = true;
    lookUpWatch(item).then((answer) => { if (current) setFound({ id: item.global_id, answer }); });
    return () => { current = false; };
  }, [item]);
  return found.id === item?.global_id ? found.answer : null;
}
