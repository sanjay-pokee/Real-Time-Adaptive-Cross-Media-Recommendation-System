import { Bell, Bookmark, Check, Clock, ThumbsUp } from 'lucide-react';
import { useContext } from 'react';
import { InteractionContext } from '../context/interactionContextObject';
import { useLibrary } from '../utils/useLibrary';
import PageHeading from './PageHeading';
import { Avatar } from './People';
import TitleGrid, { HiddenNote } from './TitleGrid';

const SHELVES = [
  { key: 'liked', label: 'Liked', icon: ThumbsUp, empty: 'Nothing liked yet', how: 'Press the thumbs up on a title. It is kept here, and your recommendations follow it.' },
  { key: 'saved', label: 'Saved', icon: Bookmark, empty: 'Nothing saved yet', how: 'Press the bookmark on any film, show, book, song or product to keep it here.' },
  { key: 'watch_later', label: 'Watch later', icon: Clock, empty: 'Nothing to watch later yet', how: 'Press the clock on a film or show to put it on this list.' },
  { key: 'finished', label: 'Finished', icon: Check, empty: 'Nothing finished yet', how: 'Open a title and press the tick once you have watched, read or heard it.' },
  { key: 'following', label: 'Following', icon: Bell, empty: 'You follow nobody yet', how: 'Open an actor, director, author or musician and press Follow.' },
];

/** What this person keeps, a shelf for each reason, latest first. */
export default function LibraryPage({ shelf, owner, userId, audience, followed, onShelf, onOpen, onPerson, onSetAge, onBrowse, offline }) {
  const { changes } = useContext(InteractionContext);
  const { shelves, status, retry } = useLibrary({ userId, ...audience, changes, enabled: true });
  const current = SHELVES.find(({ key }) => key === shelf) || SHELVES[0];
  const { items = [], hidden = 0 } = shelves?.[current.key] || {};
  const count = (key) => (key === 'following' ? followed.length : shelves && shelves[key].items.length + shelves[key].hidden);
  const following = current.key === 'following';

  return (
    <>
      <PageHeading title="My library" note={`Everything ${owner.label} liked, saved or put off for later.`} />
      <div className="gutter mt-8">
        <div className="side-scroll">
          <div className="segments" role="group" aria-label="Shelf">
            {SHELVES.map(({ key, label, icon: Icon }) => (
              <button key={key} type="button" aria-pressed={key === current.key} onClick={() => onShelf(key)} className="flex items-center gap-2 whitespace-nowrap !px-4 sm:!px-5">
                <Icon size={17} aria-hidden="true" />
                {label}
                {count(key) > 0 && <span className="num font-medium opacity-70">{count(key)}</span>}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-8">
          {following && followed.length > 0 ? (
            <ul className="m-0 grid list-none grid-cols-3 gap-x-5 gap-y-9 p-0 sm:grid-cols-4 md:grid-cols-6 xl:grid-cols-8">
              {followed.map((person) => (
                <li key={person.ref}>
                  <button type="button" className="face w-full text-center" onClick={() => onPerson(person)}>
                    <Avatar person={person} className="w-full" />
                    <span className="mt-3.5 block text-[0.9375rem] font-semibold leading-tight">{person.name}</span>
                  </button>
                </li>
              ))}
            </ul>
          ) : !following && status === 'loading' && !offline ? (
            <div className="grid grid-cols-2 gap-5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6" role="status" aria-label="Opening your library">
              {Array.from({ length: 6 }, (_, index) => <div key={index} className="skeleton aspect-[2/3]" />)}
            </div>
          ) : !following && !shelves ? (
            <Empty title="Your library could not be opened" how="Check that the engine is running, then try again.">
              <button type="button" className="btn btn-primary" onClick={retry}>Try again</button>
            </Empty>
          ) : items.length ? (
            <TitleGrid key={current.key} title="" items={items} hidden={hidden} given="Latest first" mixed onOpen={onOpen} onSetAge={onSetAge} />
          ) : hidden ? (
            <HiddenNote hidden={hidden} onSetAge={onSetAge} />
          ) : (
            <Empty title={current.empty} how={current.how}>
              <button type="button" className="btn btn-primary" onClick={onBrowse}>Find something</button>
            </Empty>
          )}
        </div>
      </div>
    </>
  );
}

function Empty({ title, how, children }) {
  return (
    <div className="mx-auto max-w-xl py-20 text-center">
      <h2 className="display text-[clamp(1.5rem,2.6vw,2.1rem)]">{title}</h2>
      <p className="mb-7 mt-4 text-lg text-ink-muted">{how}</p>
      {children}
    </div>
  );
}
