import { useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { contentTypeLabel } from '../utils/contentTypes';
import { artShape } from '../utils/images';
import PosterCard from './PosterCard';

const text = (value) => String(value || '');
const SORTS = {
  popular: { label: 'Popular' },
  newest: { label: 'Newest', by: (a, b) => text(b.release_date).localeCompare(text(a.release_date)) },
  rated: { label: 'Top rated', by: (a, b) => (Number(b.rating) || 0) - (Number(a.rating) || 0) },
};
const TYPE_ORDER = ['movie', 'show', 'book', 'finance', 'music'];

/**
 * Everything by one person or studio. `items` come best known first; the cards
 * glide to their places when the order changes.
 */
export default function TitleGrid({ title, items, hidden = 0, onOpen, onSetAge }) {
  const types = TYPE_ORDER.filter((type) => items.some((item) => item.content_type === type));
  const [type, setType] = useState(types[0]);
  const [sort, setSort] = useState('popular');
  const [said, setSaid] = useState('');
  const grid = useRef(null);
  const shown = items.filter((item) => item.content_type === type);
  if (SORTS[sort].by) shown.sort(SORTS[sort].by);

  function sortBy(next) {
    const apply = () => flushSync(() => { setSort(next); setSaid(`Sorted by ${SORTS[next].label.toLowerCase()}`); });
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
          <div className="segments" role="group" aria-label="Kind of title">
            {types.map((entry) => (
              <button key={entry} type="button" aria-pressed={entry === type} onClick={() => setType(entry)}>{contentTypeLabel(entry)}</button>
            ))}
          </div>
        ) : <p className="text-ink-muted">{shown.length} {shown.length === 1 ? 'title' : 'titles'}</p>}
        {shown.length > 3 && (
          <label className="flex items-center gap-3 text-ink-muted">
            Sort by
            <select className="pill sort-select" value={sort} onChange={(event) => sortBy(event.target.value)}>
              {Object.entries(SORTS).map(([key, { label }]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </label>
        )}
      </div>
      <p className="sr-only" role="status">{said}</p>
      <div ref={grid} className="mt-7 grid grid-cols-2 gap-x-5 gap-y-9 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
        {shown.map((item) => <PosterCard key={item.global_id} item={item} shape={artShape(type)} fluid onOpen={onOpen} />)}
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
