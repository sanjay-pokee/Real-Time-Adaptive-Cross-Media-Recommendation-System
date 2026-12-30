import { ArrowRight } from 'lucide-react';
import { useState } from 'react';
import { coverFor, monogram } from '../utils/cover';
import { photoArt } from '../utils/images';
import { lifeSpan } from '../utils/text';
import Track from './Track';

/** Someone's photograph in a circle, or their initials. `person.ref` lets the picture grow into their page. */
export function Avatar({ person, sizes = '140px', className = '', ...rest }) {
  const [failed, setFailed] = useState(false);
  const photo = person.photo_url && !failed ? photoArt(person.photo_url) : null;
  return (
    <span
      className={`avatar ${className}`}
      style={photo ? undefined : { background: coverFor({ title: person.name, content_type: 'person' }).background }}
      data-art={person.ref ? `person:${person.ref}` : undefined}
      {...rest}
    >
      {photo
        ? <img src={photo.src} srcSet={photo.srcSet} sizes={sizes} alt="" loading="lazy" onError={() => setFailed(true)} />
        : <span className="display text-[2.2em] text-white/85" aria-hidden="true">{monogram(person.name)}</span>}
    </span>
  );
}

/** A row of faces. Someone without a page of their own is shown but cannot be opened. */
export function PeopleRow({ title, people = [], inset, onPerson }) {
  if (!people.length) return null;
  return (
    <section aria-label={title}>
      <Track title={title} count={people.length} inset={inset} className="!gap-[clamp(0.9rem,1.9vw,2rem)]">
        {people.map((person) => {
          const Tag = person.ref ? 'button' : 'div';
          return (
            <Tag
              key={`${person.ref}-${person.name}-${person.role || ''}`}
              className={`w-[clamp(104px,9.4vw,142px)] text-center ${person.ref ? 'face' : ''}`}
              {...(person.ref ? { type: 'button', onClick: () => onPerson(person) } : {})}
            >
              <Avatar person={person} className="w-full" />
              <span className="mt-3.5 block text-[0.9375rem] font-semibold leading-tight">{person.name}</span>
              {person.role && <span className="mt-1 text-sm leading-tight text-ink-muted clamp-2">{person.role}</span>}
            </Tag>
          );
        })}
      </Track>
    </section>
  );
}

/** The authors of a book or the musicians on a song, introduced. */
export function Makers({ people = [], kind, onPerson }) {
  if (!people.length) return null;
  const noun = kind === 'music' ? 'artist' : 'author';
  return (
    <section>
      <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">About the {noun}{people.length > 1 ? 's' : ''}</h2>
      <div className="mt-6 grid gap-5">
        {people.map((person) => (
          <article key={person.ref} className="facts flex flex-col gap-x-8 gap-y-5 p-6 sm:flex-row sm:items-center sm:p-8">
            <button type="button" className="face flex-none" onClick={() => onPerson(person)} aria-label={`Open ${person.name}`}>
              <Avatar person={person} sizes="168px" className="w-[clamp(112px,12vw,168px)]" />
            </button>
            <div className="min-w-0">
              <h3 className="display text-[clamp(1.5rem,2.4vw,2.2rem)]">{person.name}</h3>
              {lifeSpan(person) && <p className="mt-2 text-ink-muted">{lifeSpan(person)}</p>}
              {person.bio && <p className="mt-3 max-w-[74ch] leading-relaxed text-ink clamp-3">{person.bio}</p>}
              <button type="button" className="btn mt-5" onClick={() => onPerson(person)}>
                More from {person.name} <ArrowRight size={18} aria-hidden="true" />
              </button>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
