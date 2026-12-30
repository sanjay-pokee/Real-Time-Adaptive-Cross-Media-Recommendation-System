import { ArrowLeft, ArrowUpRight, ChevronDown, Play, Sparkles } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { getSimilarItems } from '../api/client';
import { splitCategories } from '../utils/categories';
import { contentTypeLabel, contentTypeName } from '../utils/contentTypes';
import { artShape, backdropArt, tinyArtUrl } from '../utils/images';
import { bestLink } from '../utils/openLinks';
import { tintPage } from '../utils/palette';
import { factsOf, shortReason } from '../utils/reasons';
import { plainText } from '../utils/text';
import { useWatch } from '../utils/useWatch';
import Art from './Art';
import ContentFilter from './ContentFilter';
import ExplainPanel from './ExplainPanel';
import InteractionButtons from './InteractionButtons';
import LiquidGlass from './LiquidGlass';
import MaturityBadge from './MaturityBadge';
import OpenIn from './OpenIn';
import PosterCard from './PosterCard';
import Sheet from './Sheet';
import AdvisoryBanner from './AdvisoryBanner';
import TitleLogo from './TitleLogo';

/**
 * One title, full screen, over the page it was opened from.
 *
 * A modal <dialog> with its own scrolling, so the page behind keeps its place
 * and the browser handles focus and Esc. `onBack` steps back through history.
 */
export default function TitlePage({ item, results, query, userId, audience, effectiveAge, similarTypes, advisory, onOpen, onBack, onToast }) {
  const ref = useRef(null);
  const back = useRef(onBack);
  useEffect(() => { back.current = onBack; }, [onBack]);

  // Before paint, so the view transition photographs an open page.
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog.open) dialog.showModal();
    // Esc goes back one step like the button does, instead of only closing the dialog.
    const cancel = (event) => {
      if (event.target !== dialog) return;
      event.preventDefault();
      back.current();
    };
    // A second Esc in a row closes it whatever the page says; follow it.
    const closed = () => { if (!dialog.open) back.current(); };
    dialog.addEventListener('cancel', cancel);
    dialog.addEventListener('close', closed);
    return () => {
      dialog.removeEventListener('cancel', cancel);
      dialog.removeEventListener('close', closed);
      dialog.close();
    };
  }, []);

  useLayoutEffect(() => {
    if (item._focus !== 'similar') ref.current.scrollTo({ top: 0, behavior: 'instant' });
  }, [item.global_id, item._focus]);

  useEffect(() => tintPage(tinyArtUrl(item)), [item]);

  return (
    <dialog ref={ref} className="title-page" aria-label={item.title}>
      <TitleContent
        key={item.global_id}
        {...{ item, results, query, userId, audience, effectiveAge, similarTypes, advisory, onOpen, onBack, onToast }}
      />
    </dialog>
  );
}

function TitleContent({ item, results, query, userId, audience, effectiveAge, similarTypes, advisory, onOpen, onBack, onToast }) {
  const watch = useWatch(item);
  const [trailer, setTrailer] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const heading = useRef(null);
  const wide = backdropArt(item);
  const { year, rating, creators } = factsOf(item);
  const about = plainText(item.description);
  const link = bestLink(item, watch);
  const result = results.find((entry) => entry.global_id === item.global_id);
  const length = watch?.runtime
    ? `${Math.floor(watch.runtime / 60) ? `${Math.floor(watch.runtime / 60)}h ` : ''}${watch.runtime % 60}m`
    : watch?.seasons ? `${watch.seasons} season${watch.seasons > 1 ? 's' : ''}` : '';

  // The bar names the title once its own heading has scrolled away.
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setScrolled(!entry.isIntersecting && entry.boundingClientRect.top < 100), { rootMargin: '-84px 0px 0px 0px' });
    observer.observe(heading.current);
    return () => observer.disconnect();
  }, []);

  const words = (
    <div className="rise min-w-0 max-w-[44rem]">
      <div ref={heading}><TitleLogo title={item.title} logo={watch ? watch.logo_url || '' : null} /></div>
      <p style={{ '--i': 1 }} className="num mt-5 flex flex-wrap items-center gap-x-3.5 gap-y-1.5 font-semibold text-ink-muted">
        {rating && <span className="text-ink">★ {rating.toFixed(1)}</span>}
        <span className="capitalize">{contentTypeName(item.content_type)}</span>
        {year && <span>{year}</span>}
        {length && <span>{length}</span>}
        <MaturityBadge minAge={item.audience_min_age} />
      </p>
      {watch?.tagline && <p style={{ '--i': 2 }} className="mt-4 text-xl font-medium">{watch.tagline}</p>}
      {!wide && creators.length > 0 && <p style={{ '--i': 2 }} className="mt-4 text-xl font-medium clamp-2">{creators.slice(0, 3).join(', ')}</p>}
      <div style={{ '--i': 3 }} className="mt-7 flex flex-wrap items-center gap-3">
        {link && (
          <a className="btn btn-primary btn-lg" href={link.url} target="_blank" rel="noreferrer">
            {link.logo && <img src={link.logo} alt="" width="28" height="28" className="-ml-2 h-7 w-7 rounded-lg" />}
            {link.verb} on {link.name}
            <ArrowUpRight size={19} aria-hidden="true" /><span className="sr-only"> (new tab)</span>
          </a>
        )}
        {watch?.trailer_key && (
          <button type="button" className={`btn btn-lg ${link ? '' : 'btn-primary'}`} onClick={() => setTrailer(true)}>
            <Play size={18} fill="currentColor" aria-hidden="true" /> Trailer
          </button>
        )}
        <InteractionButtons item={item} userId={userId} query={query} onToast={onToast} />
      </div>
    </div>
  );

  return (
    <>
      <div className="gutter pointer-events-none sticky top-0 z-30 h-0">
        <div className={`absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-bg from-30% to-transparent transition-opacity duration-300 ${scrolled ? '' : 'opacity-0'}`} aria-hidden="true" />
        <LiquidGlass radius={27} className="pointer-events-auto inline-flex h-[54px] max-w-full translate-y-3 items-center gap-1 px-1.5">
          <button type="button" onClick={onBack} className={`btn btn-ghost h-[42px] !px-4 !text-ink ${scrolled ? '' : '!pr-5'}`}>
            <ArrowLeft size={20} aria-hidden="true" /> Back
          </button>
          {scrolled && <span className="truncate pr-5 font-semibold" aria-hidden="true">{item.title}</span>}
        </LiquidGlass>
      </div>

      {wide ? (
        <header className="title-stage">
          <div className="absolute inset-0" data-stage-art>
            <Art item={item} wide preview priority sizes="100vw" className="h-full w-full" imgClassName="object-[50%_22%]" />
          </div>
          <div className="scrim-hero" aria-hidden="true" />
          <div className="gutter absolute inset-x-0 bottom-10">{words}</div>
        </header>
      ) : (
        <header className="title-stage flex items-end" data-kind="cover">
          <Art item={item} sizes="160px" className="!absolute inset-0 scale-125 opacity-50 blur-3xl saturate-150" />
          <div className="absolute -inset-px bg-gradient-to-t from-bg from-1% via-[oklch(12%_0.008_262/0.55)] to-[oklch(12%_0.008_262/0.35)]" aria-hidden="true" />
          <div className="gutter relative flex w-full flex-col items-start gap-x-14 gap-y-8 pb-10 pt-28 md:flex-row md:items-end">
            <div data-stage-art className={`flex-none overflow-hidden rounded-[18px] shadow-[0_40px_90px_-20px_rgb(0_0_0/0.9)] ${artShape(item.content_type) === 'square' ? 'aspect-square w-[min(62vw,340px)]' : 'aspect-[2/3] w-[min(46vw,264px)]'}`}>
              <Art item={item} priority sizes="340px" className="h-full w-full" />
            </div>
            {words}
          </div>
        </header>
      )}

      <div className="gutter relative grid grid-cols-1 gap-16 pb-28 pt-8">
        <section className={`grid gap-x-16 gap-y-8 ${about ? 'lg:grid-cols-[1.7fr_1fr]' : ''}`}>
          <h2 className="sr-only">About</h2>
          {(result || about) && (
            <div>
              {result && (
                <p className="mb-5 flex items-start gap-2.5 text-[1.0625rem] font-semibold text-art">
                  <Sparkles size={20} className="mt-[3px] flex-none" aria-hidden="true" />
                  {shortReason(result, query)}
                </p>
              )}
              {about && <p className="max-w-[68ch] whitespace-pre-line text-lg leading-relaxed text-ink">{about}</p>}
            </div>
          )}
          <dl className={`m-0 gap-x-14 gap-y-4 text-[0.9375rem] ${about ? 'grid content-start' : 'flex flex-wrap'}`}>
            {(wide || about) && <Fact label={wide ? 'People' : 'By'} value={creators.slice(0, 6).join(', ')} />}
            <Fact label="Released" value={formatDate(item.release_date)} />
            <Fact label="Tags" value={splitCategories(item.categories, 10).join(', ')} />
          </dl>
        </section>

        <AdvisoryBanner advisory={advisory} />
        <OpenIn item={item} watch={watch} />
        <Cast people={watch?.cast} />

        <MoreLikeThis item={item} userId={userId} audience={audience} types={similarTypes} onOpen={onOpen} onToast={onToast} />

        {result && (
          <details className="panel p-6 sm:p-8">
            <summary className="flex items-center justify-between gap-4">
              <h2 className="display text-2xl">Why it ranked here</h2>
              <ChevronDown size={24} className="chevron flex-none" aria-hidden="true" />
            </summary>
            <div className="mt-6"><ExplainPanel item={result} results={results} effectiveAge={effectiveAge} /></div>
          </details>
        )}
      </div>

      {watch?.trailer_key && (
        <Sheet open={trailer} onClose={() => setTrailer(false)} title="Trailer" className="!w-[min(100%-2rem,72rem)]">
          <div className="aspect-video w-full bg-black">
            {trailer && (
              <iframe
                className="h-full w-full border-0"
                src={`https://www.youtube-nocookie.com/embed/${encodeURIComponent(watch.trailer_key)}?autoplay=1&rel=0`}
                title={`Trailer for ${item.title}`}
                allow="autoplay; encrypted-media; fullscreen; picture-in-picture"
                allowFullScreen
              />
            )}
          </div>
        </Sheet>
      )}
    </>
  );
}

function formatDate(value) {
  const text = String(value || '');
  if (!/^\d{4}-\d{2}-\d{2}$/.test(text)) return text.slice(0, 10);
  return new Date(`${text}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
}

function Fact({ label, value }) {
  if (!value) return null;
  return (
    <div>
      <dt className="text-ink-faint">{label}</dt>
      <dd className="m-0 mt-0.5 text-ink">{value}</dd>
    </div>
  );
}

function Cast({ people = [] }) {
  if (!people.length) return null;
  return (
    <section>
      <h2 className="display text-2xl">Cast</h2>
      <ul className="row-track -mx-[var(--gutter)] mb-0 mt-3 list-none !gap-7">
        {people.map((person) => (
          <li key={`${person.name}-${person.role}`} className="w-[116px] text-center">
            <span className="mx-auto flex h-[116px] w-[116px] items-center justify-center overflow-hidden rounded-full bg-white/10 text-2xl font-bold text-ink-faint">
              {person.photo_url
                ? <img src={person.photo_url} alt="" loading="lazy" width="116" height="116" className="h-full w-full object-cover object-[50%_20%]" />
                : person.name.slice(0, 1)}
            </span>
            <span className="mt-3 block text-[0.9375rem] font-semibold leading-tight">{person.name}</span>
            {person.role && <span className="mt-1 text-sm leading-tight text-ink-muted clamp-2">{person.role}</span>}
          </li>
        ))}
      </ul>
    </section>
  );
}

/** The engine's own "more like this", which can be narrowed to another kind of title. */
function MoreLikeThis({ item, userId, audience, types, onOpen, onToast }) {
  const [type, setType] = useState(null);
  const [answer, setAnswer] = useState({ key: null, results: [], failed: false });
  const root = useRef(null);
  const wanted = item._focus === 'similar';
  const { age, safeMode } = audience;
  const key = `${item.global_id}|${type}|${age}|${safeMode}|${userId}`;
  const loading = answer.key !== key;

  useEffect(() => {
    let current = true;
    // The viewer's age goes with this request too, or a child's film could lead to an adult one.
    getSimilarItems({ global_id: item.global_id, user_id: userId, top_k: 12, content_type: type, age, safe_mode: safeMode })
      .then((data) => { if (current) setAnswer({ key, results: data.results || [], failed: false }); })
      .catch(() => {
        if (!current) return;
        setAnswer({ key, results: [], failed: true });
        onToast({ type: 'error', message: 'Similar titles could not be loaded.' });
      });
    return () => { current = false; };
  }, [item.global_id, userId, type, age, safeMode, key, onToast]);

  // "More like this" on another page opens this one here.
  useEffect(() => {
    if (wanted) root.current.scrollIntoView({ block: 'start', behavior: 'instant' });
  }, [wanted]);

  const shape = artShape(type || item.content_type);
  return (
    <section ref={root} className="scroll-mt-24">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h2 className="display text-2xl">More like this</h2>
        {types.length > 1 && <ContentFilter value={type} onChange={setType} contentTypes={types} label="Kind of title" className="max-w-full overflow-x-auto [scrollbar-width:none]" />}
      </div>
      {loading ? (
        <div className="mt-6 grid grid-cols-2 gap-5 sm:grid-cols-4 lg:grid-cols-6" role="status" aria-label="Finding similar titles">
          {Array.from({ length: 6 }, (_, index) => <div key={index} className={`skeleton ${shape === 'square' ? 'aspect-square' : 'aspect-[2/3]'}`} />)}
        </div>
      ) : answer.results.length ? (
        <div className="mt-6 grid grid-cols-2 gap-x-5 gap-y-8 sm:grid-cols-4 lg:grid-cols-6">
          {answer.results.map((entry) => <PosterCard key={entry.global_id} item={entry} shape={shape} fluid onOpen={onOpen} />)}
        </div>
      ) : (
        <p className="mt-5 text-ink-muted">
          {type
            ? `Nothing in ${contentTypeLabel(type)} shares a person, a franchise or a theme with this, or reads close enough to it.`
            : 'Nothing close enough was found.'}
        </p>
      )}
    </section>
  );
}
