import { useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { contentTypeLabel } from '../utils/contentTypes';
import { artShape } from '../utils/images';
import PosterCard from './PosterCard';

const text = (value) => String(value || '');
const SORTS = {
  given: { label: 'Popular' },
  newest: { label: 'Newest', by: (a, b) => text(b.release_date).localeCompare(text(a.release_date)) },
  rated: { label: 'Top rated', by: (a, b) => (Number(b.rating) || 0) - (Number(a.rating) || 0) },
};
const TYPE_ORDER = ['movie', 'show', 'book', 'finance', 'music', 'health', 'industrial'];

/**
 * Everything by one person or studio, or on one shelf of the library. `items`
 * come in the order `given` names; the cards glide to their places when it
 * changes. `mixed` starts with all kinds together, square covers and tall ones on one line.
 */
export default function TitleGrid({ title, items, hidden = 0, given = SORTS.given.label, mixed = false, onOpen, onSetAge }) {
  const types = TYPE_ORDER.filter((type) => items.some((item) => item.content_type === type));
  const [chosen, setChosen] = useState(null);
  const type = types.includes(chosen) ? chosen : mixed ? null : types[0];
  const [sort, setSort] = useState('given');
  const [said, setSaid] = useState('');
  const grid = useRef(null);
  const shown = items.filter((item) => !type || item.content_type === type);
  const labelOf = (key) => (key === 'given' ? given : SORTS[key].label);
  if (SORTS[sort].by) shown.sort(SORTS[sort].by);

  function sortBy(next) {
    const apply = () => flushSync(() => { setSort(next); setSaid(`Sorted by ${labelOf(next).toLowerCase()}`); });
    const node = grid.current;
    const scope = node.startViewTransition ? node : document;
    if (!scope.startViewTransition || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      apply();
      return;
    }
    // Named only while they move: every named card is captured in any other transition too.
    node.classList.add('sorting');
    const done = () => node.classList.remove('sorting');
    const transition = scope.startViewTransition(apply);
    transition.finished.then(done, done);
    transition.ready.catch(() => {});
  }

  return (
    <section aria-label={title || 'Titles'}>
      {title && <h2 className="display mb-6 text-[clamp(1.35rem,2vw,1.9rem)]">{title}</h2>}
      <div className="flex flex-wrap items-center justify-between gap-4">
        {types.length > 1 ? (
          <div className="side-scroll">
            <div className="segments" role="group" aria-label="Kind of title">
              {(mixed ? [null, ...types] : types).map((entry) => (
                <button key={String(entry)} type="button" className="whitespace-nowrap" aria-pressed={entry === type} onClick={() => setChosen(entry)}>{entry ? contentTypeLabel(entry) : 'All'}</button>
              ))}
            </div>
          </div>
        ) : <p className="text-ink-muted">{shown.length} {shown.length === 1 ? 'title' : 'titles'}</p>}
        {shown.length > 3 && (
          <label className="flex items-center gap-3 text-ink-muted">
            Sort by
            <select className="pill sort-select" value={sort} onChange={(event) => sortBy(event.target.value)}>
              {Object.keys(SORTS).map((key) => <option key={key} value={key}>{labelOf(key)}</option>)}
            </select>
          </label>
        )}
      </div>
      <p className="sr-only" role="status">{said}</p>
      <div ref={grid} className={`mt-7 grid grid-cols-2 gap-x-5 gap-y-9 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 ${mixed ? 'items-end' : 'items-start'}`}>
        {shown.map((item) => <PosterCard key={item.global_id} item={item} shape={artShape(item.content_type)} fluid onOpen={onOpen} />)}
      </div>
      <HiddenNote hidden={hidden} onSetAge={onSetAge} />
    </section>
  );
}

export function HiddenNote({ hidden, onSetAge }) {
  if (!hidden) return null;
  return (
    <p className="mt-8 flex flex-wrap items-center gap-x-4 gap-y-2 text-ink-muted">
      {hidden} more {hidden === 1 ? 'title is' : 'titles are'} for older viewers.
      <button type="button" className="btn" onClick={onSetAge}>Set age</button>
    </p>
  );
}
