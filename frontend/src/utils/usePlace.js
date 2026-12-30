import { useCallback, useEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';

// An open transition takes every click, so one that stalls must not hold the page.
const LONGEST_TRANSITION_MS = 1100;
const HOME = { page: { kind: 'browse', type: null }, titles: [] };

function savedPlace() {
  const saved = window.history.state?.nexus;
  return saved?.page && Array.isArray(saved.titles) ? saved : HOME;
}

const findArt = (id) => {
  // A page open on top hides the same picture on the page below it.
  const top = document.querySelector('.title-page[open]') || document;
  const matches = [...top.querySelectorAll(`[data-art="${CSS.escape(id)}"]`)];
  return matches.find((node) => {
    const box = node.getBoundingClientRect();
    return box.width > 0 && box.bottom > 0 && box.top < window.innerHeight && box.right > 0 && box.left < window.innerWidth;
  });
};
const stageArt = () => document.querySelector('.title-page[open] [data-stage-art]');

/**
 * Where the viewer is: a browsing page or a search, with any title, person or
 * studio pages opened on top. Each step is a browser history entry, so Back, a swipe and a reload
 * all do what they do everywhere else.
 *
 * Opening a title names its picture `title-art` before the change and the new
 * page's photograph after it, and the browser grows one into the other.
 */
export function usePlace() {
  const [place, setPlace] = useState(savedPlace);
  const placeRef = useRef(place);

  const show = useCallback((next, { artId, animate = true, scroll } = {}) => {
    const apply = () => {
      placeRef.current = next;
      flushSync(() => setPlace(next));
      // Here and not after: the old page would be seen jumping first.
      if (scroll !== undefined) window.scrollTo({ top: scroll, behavior: 'instant' });
    };
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!document.startViewTransition || document.hidden || still || !animate) {
      apply();
      return;
    }
    if (!next.titles.length && !placeRef.current.titles.length) {
      // Another section: the menu stays live, so its light can flow across, and only the page below it arrives.
      apply();
      document.querySelector('main')?.animate(
        [{ opacity: 0, translate: '0 22px' }, { opacity: 1, translate: '0 0' }],
        { duration: 520, easing: 'cubic-bezier(0.16, 1, 0.3, 1)' },
      );
      return;
    }
    const opening = next.titles.length > placeRef.current.titles.length;
    const before = artId ? (opening ? findArt(artId) : stageArt()) : null;
    // A face stays round on its way; a poster keeps its corners.
    const name = artId?.startsWith('person:') ? 'person-art' : 'title-art';
    if (before) before.style.viewTransitionName = name;
    let after = null;
    const transition = document.startViewTransition(() => {
      if (before) before.style.viewTransitionName = '';
      apply();
      after = before ? (opening ? stageArt() : findArt(artId)) : null;
      if (after) after.style.viewTransitionName = name;
    });
    const clean = () => { if (after) after.style.viewTransitionName = ''; };
    transition.finished.then(clean, clean);
    setTimeout(() => transition.skipTransition(), LONGEST_TRANSITION_MS);
    // A second click cuts the first animation short. That is not an error.
    transition.ready.catch(() => {});
    transition.updateCallbackDone.catch(() => {});
  }, []);

  const go = useCallback((next, options = {}) => {
    if (options.replace) {
      window.history.replaceState({ nexus: next }, '');
    } else {
      // Remembered on the entry being left, for the way back.
      window.history.replaceState({ nexus: placeRef.current, scroll: window.scrollY }, '');
      window.history.pushState({ nexus: next }, '');
    }
    show(next, options);
  }, [show]);

  useEffect(() => {
    // The browser would restore the scroll before the page it belongs to is drawn.
    window.history.scrollRestoration = 'manual';
    // The first entry gets a state too, so returning to it is recognised.
    if (!window.history.state?.nexus) window.history.replaceState({ nexus: placeRef.current }, '');
    function onPop(event) {
      const next = savedPlace();
      const closing = next.titles.length < placeRef.current.titles.length;
      const artId = closing ? placeRef.current.titles.at(-1)?.global_id : next.titles.at(-1)?.global_id;
      // A title page lies over its page, which has not moved.
      const samePage = JSON.stringify(next.page) === JSON.stringify(placeRef.current.page);
      show(next, { artId, animate: !event.hasUAVisualTransition, scroll: samePage ? undefined : event.state?.scroll || 0 });
    }
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [show]);

  const openPage = useCallback((page) => {
    go({ page, titles: [] }, { scroll: 0 });
  }, [go]);

  /** Change something about this page, such as a filter, without a new step in history. */
  const updatePage = useCallback((changes) => {
    const { page, titles } = placeRef.current;
    go({ page: { ...page, ...changes }, titles }, { replace: true, animate: false });
  }, [go]);

  const openTitle = useCallback((item, options = {}) => {
    const { page, titles } = placeRef.current;
    if (titles.at(-1)?.global_id === item.global_id) return;
    go({ page, titles: [...titles, { ...item, _focus: options.focus || null }] }, { artId: item.global_id });
  }, [go]);

  const openPerson = useCallback(({ ref, name, photo_url }) => {
    openTitle({ global_id: `person:${ref}`, _kind: 'person', ref, title: name, photo_url });
  }, [openTitle]);

  const openStudio = useCallback(({ ref, name, logo_url, country }) => {
    openTitle({ global_id: `studio:${ref}`, _kind: 'studio', ref, title: name, logo_url, country });
  }, [openTitle]);

  const back = useCallback(() => window.history.back(), []);

  return { page: place.page, titles: place.titles, openPage, updatePage, openTitle, openPerson, openStudio, back };
}

/** Forget the place, so the next person to sign in starts at the front page. */
export function resetPlace() {
  window.history.replaceState(null, '');
}
