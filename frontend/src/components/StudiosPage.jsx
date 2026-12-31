import { useEffect, useState } from 'react';
import { countryName, plainLetters } from '../utils/text';
import { StudioTile } from './Facts';
import FilterBox from './FilterBox';
import PageHeading from './PageHeading';

const LOGOS = 'https://image.tmdb.org/t/p/w300';
const KINDS = [
  { value: null, label: 'All' },
  { value: 'company', label: 'Studios' },
  { value: 'network', label: 'Channels and services' },
];

/** Their country in words, to search by, and shown for the few that share a name: TBS is one channel in Japan and another in the US. */
function withPlaces(list) {
  const names = new Map();
  for (const { name } of list) names.set(name, (names.get(name) || 0) + 1);
  return list.map((studio) => {
    const place = studio.country ? countryName(studio.country) : '';
    return { ...studio, place, caption: names.get(studio.name) > 1 && place ? `${studio.name}, ${place}` : studio.name };
  });
}

/** Every studio and channel with a page worth opening, the busiest first. Listed by scripts/record_demo_details.py. */
export default function StudiosPage({ onStudio }) {
  const [studios, setStudios] = useState([]);
  const [typed, setTyped] = useState('');
  const [kind, setKind] = useState(null);
  useEffect(() => {
    let current = true;
    // On its own, so the front page does not carry the list.
    import('../data/studios.json').then(({ default: list }) => { if (current) setStudios(withPlaces(list)); });
    return () => { current = false; };
  }, []);

  const wanted = plainLetters(typed);
  const shown = studios.filter(({ ref, name, place }) => (!kind || ref.startsWith(kind)) && (plainLetters(name).includes(wanted) || plainLetters(place).startsWith(wanted)));

  return (
    <>
      <PageHeading title="Studios" note="Who made it, or where it ran. Pick one to see its films and shows.">
        <FilterBox label="Find a studio, channel or country" value={typed} onChange={setTyped} />
      </PageHeading>
      <div className="gutter mt-8">
        <div role="group" aria-label="Kind of studio" className="side-scroll flex gap-2">
          {KINDS.map(({ value, label }) => (
            <button key={label} type="button" className="pill flex-none" aria-pressed={value === kind} onClick={() => setKind(value)}>{label}</button>
          ))}
        </div>
        <p className="mb-5 mt-7 text-ink-muted" role="status">
          {studios.length > 0 && (shown.length ? `${shown.length} ${shown.length === 1 ? 'name' : 'names'}` : `Nothing here matches “${typed}”.`)}
        </p>
        <ul className="tile-grid m-0 list-none p-0">
          {shown.map(({ logo, caption, place: _place, ...studio }) => (
            <li key={studio.ref} className="min-w-0">
              <StudioTile studio={{ ...studio, logo_url: `${LOGOS}${logo}` }} onStudio={onStudio} className="h-[clamp(84px,8vw,124px)] w-full px-6" />
              <span className="mt-2.5 block truncate text-center text-sm font-semibold text-ink-muted" aria-hidden="true">{caption}</span>
            </li>
          ))}
        </ul>
      </div>
    </>
  );
}
