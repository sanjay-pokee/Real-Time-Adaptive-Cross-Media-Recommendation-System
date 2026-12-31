import { useEffect, useState } from 'react';
import { splitCategories } from '../utils/categories';
import { languageName, languageTag } from '../utils/languages';
import { factsOf } from '../utils/reasons';
import { formatDate, runningTime } from '../utils/text';

const dollars = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;

/** How long it is, and when it would end if you started now, kept right while the page is open. */
function Runtime({ minutes }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 20000);
    return () => clearInterval(timer);
  }, []);
  const time = new Date(now + minutes * 60000).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
  return <>{runningTime(minutes)}<span className="font-medium text-ink-muted"> · Ends {time}</span></>;
}

/** TMDB's genres are capitalised; its keywords and series names, which follow them, are not genres. */
const genres = (item) => splitCategories(item.categories, 12).filter((name) => /^[A-Z]/.test(name) && !name.endsWith('Collection')).slice(0, 4);

function People({ people, onPerson }) {
  return people.map((person, index) => (
    <span key={person.ref || person.name}>
      {index > 0 && ', '}
      {person.ref
        ? <button type="button" className="font-semibold underline decoration-ink-faint underline-offset-4 transition-colors hover:decoration-ink" onClick={() => onPerson(person)}>{person.name}</button>
        : person.name}
    </span>
  ));
}

/** What there is to know about a title at a glance, and who produced it. */
export default function Facts({ item, watch, makers, onPerson, onStudio }) {
  const film = item.content_type === 'movie';
  const show = item.content_type === 'show';
  const madeBy = watch?.made_by?.length ? watch.made_by : makers;
  const { creators } = factsOf(item);
  const byLine = { movie: 'Directed by', show: 'Created by', book: 'Written by', music: 'Performed by', finance: 'Written by' }[item.content_type] || 'Made by';

  const rows = [
    ['Runtime', film && watch?.runtime > 0 && <Runtime key="runtime" minutes={watch.runtime} />],
    ['Length', show && watch?.seasons > 0 && [plural(watch.seasons, 'season'), watch.episodes && plural(watch.episodes, 'episode')].filter(Boolean).join(' · ')],
    [byLine, madeBy?.length ? <People key="people" people={madeBy} onPerson={onPerson} /> : !film && !show && creators.slice(0, 3).join(', ')],
    ['Language', watch?.language || languageName(item.language)],
    ['Original title', item.original_title && <span key="original" lang={languageTag(item.language) || undefined} dir="auto">{item.original_title}</span>],
    [show ? 'First aired' : film ? 'Release date' : 'Released', formatDate(item.release_date)],
    ['Status', watch?.status && watch.status !== 'Released' && (watch.status === 'Returning Series' ? 'More to come' : watch.status)],
    ['Budget', watch?.budget > 0 && dollars.format(watch.budget)],
    ['Revenue', watch?.revenue > 0 && dollars.format(watch.revenue)],
    [film || show ? 'Genres' : 'Tags', (film || show ? genres(item) : splitCategories(item.categories, 5)).join(', ')],
  ].filter(([, value]) => value);

  return (
    <div className="min-w-0">
      <dl className="facts m-0">
        {rows.map(([label, value]) => (
          <div key={label} className="facts-row">
            <dt className="flex-none text-ink-muted">{label}</dt>
            <dd className="num m-0 min-w-0 text-right font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      {watch?.studios?.length > 0 && (
        <ul className="m-0 mt-5 flex list-none flex-wrap gap-3 p-0" aria-label="Studios">
          {watch.studios.slice(0, 4).map((studio) => <li key={studio.name}><StudioTile studio={studio} onStudio={onStudio} /></li>)}
        </ul>
      )}
    </div>
  );
}

/** A studio's logo on a light tile, since most are drawn for white paper. Its name stands in for a missing one. */
export function StudioTile({ studio, onStudio, className = 'h-[62px] min-w-[104px] max-w-[190px] px-4' }) {
  const logo = studio.logo_url
    ? <img src={studio.logo_url} alt="" loading="lazy" className="max-h-[64%] max-w-full object-contain" />
    : <span className="text-center text-sm font-bold leading-tight clamp-2">{studio.name}</span>;
  if (!studio.ref) return <span className={`studio-tile ${className}`} title={studio.name}>{logo}<span className="sr-only">{studio.logo_url ? studio.name : ''}</span></span>;
  return (
    <button type="button" className={`studio-tile ${className}`} title={`More from ${studio.name}`} aria-label={`More from ${studio.name}`} data-art={`studio:${studio.ref}`} onClick={() => onStudio(studio)}>
      {logo}
    </button>
  );
}
