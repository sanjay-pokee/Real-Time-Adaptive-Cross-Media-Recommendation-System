import { ArrowRight, Clock, Loader2, Search, ShieldAlert, User, X } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import { getSuggestions } from '../api/client';
import { thumbFor } from '../utils/cover';
import { TYPE_STYLE, FALLBACK_TYPE_STYLE } from '../utils/contentTypes';
import LiquidGlass from './LiquidGlass';

const DEBOUNCE_MS = 200;

/** "Movie - Drama" from the engine, in the words the rest of the page uses. */
function hintOf({ kind, hint }) {
  if (kind === 'person') return hint || 'Person';
  return String(hint || '').replace(/^Movie\b/, 'Film').replace(' - ', '  ·  ');
}

/** The title's picture, or an icon when it has none or it fails to load. */
function SuggestionPicture({ suggestion }) {
  const [broken, setBroken] = useState(false);
  const src = broken ? '' : thumbFor(suggestion.image_url);
  // The hint starts with the type: "Movie · 2010".
  const type = String(suggestion.hint || '').split(/\W/)[0].toLowerCase();
  const Icon = suggestion.kind === 'person' ? User : (TYPE_STYLE[type] || FALLBACK_TYPE_STYLE).icon;
  return (
    <span className="flex h-[60px] w-[42px] flex-none items-center justify-center overflow-hidden rounded-lg bg-white/10 text-ink-muted">
      {src
        ? <img src={src} alt="" width="42" height="60" className="h-full w-full object-cover" onError={() => setBroken(true)} />
        : <Icon size={18} aria-hidden="true" />}
    </span>
  );
}

/**
 * The search box: suggestions with pictures while typing, and what this person
 * searched before when it is focused and empty.
 *
 * `onSetAge` opens the age question, offered beside a title that matches but is
 * hidden because no age is known.
 */
export default function SearchBar({
  initial = '', onSearch, onSetAge, loading, disabled, audience, recent = [], onForget, autoFocus = false, placeholder,
}) {
  const [value, setValue] = useState(initial);
  const [found, setFound] = useState({ suggestions: [], hidden: [] });
  const [looking, setLooking] = useState(false);
  const [activeIdx, setActiveIdx] = useState(-1);
  const [open, setOpen] = useState(false);
  const root = useRef(null);
  const list = useRef(null);
  const input = useRef(null);
  const timer = useRef(null);
  // Number of the newest lookup. An answer to any older one is ignored.
  const lookup = useRef(0);
  const listId = useId();

  // The box shows the search on screen, also after Back or a picked example.
  const [synced, setSynced] = useState(initial);
  if (synced !== initial) {
    setSynced(initial);
    setValue(initial);
  }

  // Read at request time, so a delayed lookup uses the viewer's current age.
  const audienceRef = useRef(audience);
  useEffect(() => { audienceRef.current = audience; }, [audience]);
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => { if (autoFocus) input.current?.focus(); }, [autoFocus]);

  const showRecent = !value.trim() && recent.length > 0;
  const options = showRecent
    ? recent.map((query) => ({ kind: 'recent', label: query, query }))
    : found.suggestions;
  const listOpen = open && (options.length > 0 || (!showRecent && found.hidden.length > 0));

  // On the front page the box sits low, so the page moves up until the whole list shows.
  useEffect(() => {
    if (!listOpen) return;
    const top = root.current.getBoundingClientRect().top;
    const hidden = list.current.getBoundingClientRect().bottom + 20 - window.innerHeight;
    const distance = Math.min(hidden, top - 92);
    if (distance <= 0 || root.current.closest('dialog')) return;
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollBy({ top: distance, behavior: calm ? 'instant' : 'smooth' });
  }, [listOpen, options.length]);

  useEffect(() => {
    if (activeIdx >= 0) document.getElementById(`${listId}-${activeIdx}`)?.scrollIntoView({ block: 'nearest' });
  }, [activeIdx, listId]);

  /** Close the list, and drop any lookup still waiting or on its way. */
  function dismiss() {
    clearTimeout(timer.current);
    lookup.current += 1;
    setLooking(false);
    setOpen(false);
    setActiveIdx(-1);
    setFound({ suggestions: [], hidden: [] });
  }

  // Looked up from typing only, never from the text changing. A search sets the
  // text too, so following it reopened the list over the results.
  function handleType(text) {
    setValue(text);
    clearTimeout(timer.current);
    setActiveIdx(-1);
    const number = ++lookup.current;
    const q = text.trim();
    if (q.length < 2) {
      setLooking(false);
      setFound({ suggestions: [], hidden: [] });
      setOpen(!q);
      return;
    }
    timer.current = setTimeout(async () => {
      setLooking(true);
      let answer = {};
      try {
        answer = await getSuggestions(q, 8, audienceRef.current || {});
      } catch {
        /* no suggestions this time; pressing Enter still searches */
      }
      if (number !== lookup.current) return;
      setFound({ suggestions: answer.suggestions || [], hidden: answer.hidden || [] });
      setLooking(false);
      setOpen(true);
    }, DEBOUNCE_MS);
  }

  function submit(text = value) {
    const query = text.trim();
    if (!query || disabled) return;
    setValue(query);
    dismiss();
    input.current?.blur();
    onSearch(query);
  }

  function handleKey(event) {
    // An Enter that confirms a word in a Japanese or Chinese keyboard is not a search.
    if (event.nativeEvent.isComposing) return;
    if (event.key === 'Escape' && listOpen) {
      // Without preventDefault it would also close the dialog this box may sit in.
      event.preventDefault();
      dismiss();
    } else if (listOpen && options.length && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
      event.preventDefault();
      const step = event.key === 'ArrowDown' ? 1 : -1;
      setActiveIdx((current) => Math.min(Math.max(current + step, -1), options.length - 1));
    } else if (event.key === 'Enter') {
      event.preventDefault();
      submit(listOpen && activeIdx >= 0 ? options[activeIdx].query : value);
    }
  }

  return (
    <div ref={root} className="relative" role="search">
      <LiquidGlass radius={34} className="flex h-[68px] items-center gap-1 pl-5 pr-2.5 sm:pl-6" style={{ '--glass-ink': 0.5 }}>
        <Search size={22} className="flex-none text-ink" aria-hidden="true" />
        <input
          ref={input}
          type="text"
          enterKeyHint="search"
          autoComplete="off"
          spellCheck={false}
          value={value}
          onChange={(event) => handleType(event.target.value)}
          onKeyDown={handleKey}
          onFocus={() => setOpen(true)}
          onClick={() => setOpen(true)}
          onBlur={dismiss}
          role="combobox"
          aria-label="Search"
          aria-autocomplete="list"
          aria-expanded={listOpen}
          aria-controls={listId}
          aria-activedescendant={activeIdx >= 0 ? `${listId}-${activeIdx}` : undefined}
          placeholder={placeholder || 'Say what you feel like'}
          disabled={disabled}
          className="h-full min-w-0 flex-1 border-0 bg-transparent px-3 text-[1.0625rem] font-medium text-ink outline-none placeholder:text-ink-muted sm:px-4 sm:text-[1.1875rem]"
        />
        {looking && <Loader2 size={18} className="flex-none animate-spin text-ink-muted" aria-hidden="true" />}
        {value && (
          <button
            type="button"
            className="btn btn-ghost btn-icon"
            aria-label="Clear the search box"
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => { handleType(''); input.current?.focus(); }}
          >
            <X size={19} aria-hidden="true" />
          </button>
        )}
        <button type="button" className="btn btn-primary h-12 w-12 flex-none !p-0" disabled={loading || disabled || !value.trim()} onClick={() => submit()} aria-label="Search">
          {loading ? <Loader2 size={20} className="animate-spin" aria-hidden="true" /> : <ArrowRight size={21} aria-hidden="true" />}
        </button>
      </LiquidGlass>

      {listOpen && (
        // Keeps focus in the box, so a click inside is not a blur that closes the list first.
        <div
          ref={list}
          className="absolute inset-x-0 top-[calc(100%+10px)] z-50 overflow-hidden rounded-[26px] bg-surface-2 p-2 shadow-[0_30px_80px_-10px_rgb(0_0_0/0.85),inset_0_0_0_1px_var(--line)]"
          onMouseDown={(event) => event.preventDefault()}
        >
          {showRecent && (
            <div className="flex items-center justify-between py-1 pl-4 pr-1">
              <span className="label" id={`${listId}-label`}>Recent searches</span>
              <button type="button" className="btn btn-ghost min-h-9 px-3 text-sm" onClick={() => onForget?.()}>Clear all</button>
            </div>
          )}
          <ul id={listId} role="listbox" aria-label={showRecent ? 'Recent searches' : 'Suggestions'} className="m-0 max-h-[min(37rem,62svh)] list-none overflow-y-auto overscroll-contain p-0 [scrollbar-width:thin]">
            {options.map((option, idx) => (
              <li
                key={`${option.kind}-${option.label}-${option.hint || ''}`}
                id={`${listId}-${idx}`}
                role="option"
                aria-selected={idx === activeIdx}
                onClick={() => submit(option.query)}
                // Only a mouse that moved: the list can open under a resting one, and Enter must not pick from there.
                onMouseMove={(event) => { if (event.movementX || event.movementY) setActiveIdx(idx); }}
                className={`flex cursor-pointer items-center gap-4 rounded-[18px] px-3 py-1.5 ${idx === activeIdx ? 'bg-white/10' : ''}`}
              >
                {option.kind === 'recent' ? (
                  <>
                    <Clock size={18} className="ml-1 flex-none text-ink-faint" aria-hidden="true" />
                    <span className="min-w-0 flex-1 truncate py-1.5 text-base">{option.label}</span>
                    <button
                      type="button"
                      tabIndex={-1}
                      className="btn btn-ghost btn-icon h-9 w-9"
                      aria-label={`Forget “${option.label}”`}
                      onClick={(event) => { event.stopPropagation(); setActiveIdx(-1); onForget?.(option.query); }}
                    >
                      <X size={16} aria-hidden="true" />
                    </button>
                  </>
                ) : (
                  <>
                    <SuggestionPicture suggestion={option} />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-base font-semibold">{option.label}</span>
                      <span className="block truncate text-sm text-ink-muted">{hintOf(option)}</span>
                    </span>
                  </>
                )}
              </li>
            ))}
          </ul>
          {!showRecent && found.hidden.length > 0 && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3" role="status">
              <ShieldAlert size={18} className="flex-none text-warn" aria-hidden="true" />
              <p className="min-w-0 flex-1 text-sm text-ink-muted">
                <span className="font-semibold text-ink">{found.hidden.map((title) => `${title.label} (${title.min_age}+)`).join(', ')}</span>
                {found.hidden.length > 1 ? ' are' : ' is'} hidden because your age isn’t set.
              </p>
              {onSetAge && (
                <button type="button" onClick={() => { dismiss(); onSetAge(); }} className="btn btn-primary min-h-10 text-sm">Set age</button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
