import { useSyncExternalStore } from 'react';

/**
 * How this browser shows the site: theme, text size and so on. One set for
 * everyone who uses it, unlike what utils/viewer.js keeps for each person.
 *
 * index.html reads the theme from the same place before the first paint.
 */
const KEY = 'nexus_settings';
export const DEFAULTS = { theme: 'dark', text: 100, tint: true, autoplay: true, topK: 10 };
const ALLOWED = {
  theme: (value) => ['system', 'light', 'dark'].includes(value),
  text: (value) => [90, 100, 112, 125].includes(value),
  tint: (value) => typeof value === 'boolean',
  autoplay: (value) => typeof value === 'boolean',
  topK: (value) => Number.isInteger(value) && value >= 3 && value <= 20,
};
const GROUND = { light: '#f5f6f8', dark: '#0a0b0e' };

const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
const listeners = new Set();

function read() {
  let saved = {};
  try {
    saved = JSON.parse(window.localStorage.getItem(KEY) || '{}') || {};
  } catch {
    /* unreadable: the defaults */
  }
  return Object.fromEntries(Object.entries(DEFAULTS).map(([name, value]) => [name, ALLOWED[name](saved[name]) ? saved[name] : value]));
}

let current = read();

function apply() {
  const { theme, text, tint } = current;
  const shown = theme === 'system' ? (systemDark.matches ? 'dark' : 'light') : theme;
  // The style in index.html turns this into the page's color-scheme, and every colour follows from that.
  document.querySelector('meta[name="color-scheme"]').content = theme === 'system' ? 'light dark' : theme;
  document.querySelector('meta[name="theme-color"]').content = GROUND[shown];
  document.documentElement.style.fontSize = text === 100 ? '' : `${text}%`;
  document.documentElement.toggleAttribute('data-large-text', text > 100);
  if (!tint) document.documentElement.style.removeProperty('--art');
}

function change(next) {
  current = next;
  apply();
  listeners.forEach((listener) => listener());
}

export const getSettings = () => current;

export function setSetting(name, value) {
  const next = { ...current, [name]: value };
  current = next; // at once, for a second change before this one is drawn
  try {
    window.localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: it still holds for this visit */
  }
  const calm = document.hidden || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (name !== 'theme' || calm || !document.startViewTransition) change(current);
  else document.startViewTransition(() => change(current)).ready.catch(() => {});
}

export function startSettings() {
  apply();
  systemDark.addEventListener('change', () => change({ ...current }));
  // Changed in another tab.
  window.addEventListener('storage', (event) => { if (event.key === KEY || event.key === null) change(read()); });
}

const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export const useSettings = () => useSyncExternalStore(subscribe, getSettings);
export const useSystemDark = () => useSyncExternalStore(subscribe, () => systemDark.matches);
