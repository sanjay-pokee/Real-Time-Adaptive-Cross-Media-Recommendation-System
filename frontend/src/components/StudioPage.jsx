import { countryName } from '../utils/text';
import { useStudio } from '../utils/useWatch';
import { StudioTile } from './Facts';
import TitleGrid, { HiddenNote } from './TitleGrid';

/** Everything here from one studio or channel. */
export default function StudioPage({ entry, audience, heading, onOpen, onSetAge }) {
  const studio = useStudio(entry.ref, audience);
  const ready = studio && !studio.failed;
  const kind = entry.ref.startsWith('network:') ? 'Channel' : 'Studio';
  const country = (ready && studio.country) || entry.country;

  return (
    <>
      <div className="ambience !absolute !z-0" aria-hidden="true" />
      <div className="gutter relative pb-28 pt-[calc(var(--nav-h)+2.25rem)]">
        <header className="flex flex-wrap items-center gap-x-8 gap-y-6">
          <span data-stage-art className="inline-flex rounded-[24px] shadow-[0_30px_70px_-24px_rgb(0_0_0/0.9)]">
            <StudioTile studio={{ name: entry.title, logo_url: entry.logo_url || (ready && studio.logo_url) }} className="h-[clamp(84px,9vw,132px)] min-w-[clamp(120px,13vw,190px)] max-w-[260px] !rounded-[24px] px-6" />
          </span>
          <div className="rise min-w-0">
            <h1 ref={heading} className="display text-[clamp(2.1rem,4.8vw,4.4rem)]">{entry.title}</h1>
            <p style={{ '--i': 1 }} className="mt-2 text-lg text-ink-muted">{[kind, country && countryName(country)].filter(Boolean).join(' · ')}</p>
          </div>
        </header>
        <div className="mt-12">
          {!studio ? (
            <div className="grid grid-cols-2 gap-5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6" role="status" aria-label={`Finding titles from ${entry.title}`}>
              {Array.from({ length: 12 }, (_, index) => <div key={index} className="skeleton aspect-[2/3]" />)}
            </div>
          ) : studio.failed ? (
            <p className="text-ink-muted" role="status">These titles could not be loaded. Go back and open the page again to retry.</p>
          ) : studio.items.length ? (
            <TitleGrid items={studio.items} hidden={studio.hidden} onOpen={onOpen} onSetAge={onSetAge} />
          ) : studio.hidden ? (
            <HiddenNote hidden={studio.hidden} onSetAge={onSetAge} />
          ) : <p className="text-ink-muted">Nothing from {entry.title} is in this catalogue.</p>}
        </div>
      </div>
    </>
  );
}
