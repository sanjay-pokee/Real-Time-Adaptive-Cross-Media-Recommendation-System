import { Bell, BellRing, Cake, MapPin } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { photoArt } from '../utils/images';
import { tintPage } from '../utils/palette';
import { lifeSpan } from '../utils/text';
import { usePerson } from '../utils/useWatch';
import BrandIcon from './BrandIcon';
import { Avatar } from './People';
import TitleGrid, { HiddenNote } from './TitleGrid';
import Track from './Track';
import WideCard from './WideCard';

const KNOWN_FOR = 10;

/** One actor, director, author or musician. `entry` holds what the page they were opened from knew. */
export default function PersonPage({ entry, audience, following, heading, onFollow, onOpen, onSetAge }) {
  const person = usePerson(entry.ref, audience);
  const loading = person === null;
  const known = { name: entry.title, photo_url: entry.photo_url, ref: entry.ref };
  const about = person && !person.failed ? person : { ...known, jobs: [], links: [], items: [], hidden: 0 };
  const photo = about.photo_url || known.photo_url;
  const { items } = about;
  const wide = items.filter((item) => item.backdrop_url).slice(0, KNOWN_FOR);
  const screen = about.kind === 'screen';
  const span = lifeSpan(about);

  useEffect(() => tintPage(photo ? photoArt(photo).src : ''), [photo]);

  return (
    <>
      <header className="relative">
        {photo && (
          <div className="absolute inset-x-0 top-0 h-[70svh] overflow-hidden" aria-hidden="true">
            <img src={photoArt(photo).src} alt="" className="h-full w-full scale-150 object-cover opacity-30 blur-[90px] saturate-150" />
            <div className="absolute inset-0 bg-[linear-gradient(to_bottom,transparent,color-mix(in_oklab,var(--bg)_58%,transparent)_45%,color-mix(in_oklab,var(--bg)_91%,transparent)_76%,var(--bg))]" />
          </div>
        )}
        <div className="gutter relative flex flex-col gap-x-[clamp(2rem,4vw,4rem)] gap-y-8 pb-14 pt-[calc(var(--nav-h)+2.5rem)] md:flex-row md:items-start">
          {/* The photo they were opened from first, so the picture does not change as it lands. */}
          <Avatar person={{ ...known, photo_url: photo, ref: '' }} data-stage-art sizes="280px" className="w-[clamp(150px,19vw,280px)] shadow-[0_40px_90px_-24px_var(--drop)]" />
          <div className="rise min-w-0 max-w-[62rem] flex-1 md:pt-3">
            <div className="flex flex-wrap items-center gap-x-6 gap-y-4">
              <h1 ref={heading} className="display text-[clamp(2.3rem,5vw,4.6rem)]">{about.name}</h1>
              <button type="button" className={`btn ${following ? '' : 'btn-primary'}`} aria-pressed={following} onClick={() => onFollow({ ref: entry.ref, name: about.name, photo_url: photo })}>
                {following ? <BellRing size={18} className="pop" aria-hidden="true" /> : <Bell size={18} aria-hidden="true" />}
                {following ? 'Following' : 'Follow'}
              </button>
            </div>
            {about.jobs.length > 0 && <p style={{ '--i': 1 }} className="mt-4 text-xl font-semibold">{about.jobs.join(' · ')}</p>}
            {(span || about.place || about.links.length > 0) && (
              <div style={{ '--i': 2 }} className="mt-5 flex flex-wrap items-center gap-x-7 gap-y-3 text-ink-muted">
                {span && <span className="flex items-center gap-2.5"><Cake size={19} aria-hidden="true" />{span}</span>}
                {about.place && <span className="flex items-center gap-2.5"><MapPin size={19} aria-hidden="true" />{about.place}</span>}
                {about.links.length > 0 && (
                  <span className="flex items-center gap-2">
                    {about.links.map((link) => (
                      <a key={link.name} href={link.url} target="_blank" rel="noreferrer" title={link.name} aria-label={`${about.name} on ${link.name} (new tab)`} className="btn btn-icon !text-ink">
                        <BrandIcon name={link.name} size={link.name === 'Open Library' ? 24 : 20} tile={false} />
                      </a>
                    ))}
                  </span>
                )}
              </div>
            )}
            {loading ? (
              <div className="mt-6 grid gap-3" role="status" aria-label={`Looking up ${known.name}`}>
                {['100%', '94%', '61%'].map((width) => <span key={width} className="skeleton h-5" style={{ width }} />)}
              </div>
            ) : person.failed ? (
              <p className="mt-6 text-ink-muted" role="status">More about {known.name} could not be loaded. Go back and open the page again to retry.</p>
            ) : <Biography person={about} />}
          </div>
        </div>
      </header>

      <div className="gutter relative grid grid-cols-1 gap-16 pb-28">
        {screen && wide.length > 0 && (
          <section aria-label="Known for">
            <Track title="Known for" count={wide.length} inset>
              {wide.map((item) => <WideCard key={item.global_id} item={item} onOpen={onOpen} />)}
            </Track>
            {items.length <= wide.length && <HiddenNote hidden={about.hidden} onSetAge={onSetAge} />}
          </section>
        )}
        {(screen ? items.length > wide.length : items.length > 0) && (
          <TitleGrid
            title={screen ? 'All titles here' : about.kind === 'artist' ? `Songs by ${about.name}` : `Books by ${about.name}`}
            items={items}
            hidden={about.hidden}
            onOpen={onOpen}
            onSetAge={onSetAge}
          />
        )}
        {person && !person.failed && !items.length && (
          about.hidden ? <HiddenNote hidden={about.hidden} onSetAge={onSetAge} /> : <p className="text-ink-muted">Nothing here that you can open.</p>
        )}
      </div>
    </>
  );
}

function Biography({ person }) {
  const text = useRef(null);
  const [open, setOpen] = useState(false);
  const [cut, setCut] = useState(false);
  useEffect(() => {
    const node = text.current;
    if (node) setCut(node.scrollHeight > node.clientHeight + 4);
  }, [person.bio]);
  if (!person.bio) return null;
  return (
    <div style={{ '--i': 3 }} className="mt-6 max-w-[78ch]">
      <p ref={text} className={`whitespace-pre-line text-lg leading-relaxed text-ink ${open ? '' : 'clamp-4'}`}>{person.bio}</p>
      <p className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-sm text-ink-faint">
        {cut && (
          <button type="button" className="text-[0.9375rem] font-semibold text-ink underline-offset-4 hover:underline" aria-expanded={open} onClick={() => setOpen(!open)}>
            {open ? 'Show less' : 'Read more'}
          </button>
        )}
        {person.source && <span>From <a className="underline underline-offset-2" href={person.source.url} target="_blank" rel="noreferrer">{person.source.name}</a></span>}
      </p>
    </div>
  );
}
