import { ArrowUpRight, ChevronDown, Play, Sparkles } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { getSimilarItems } from '../api/client';
import { contentTypeLabel, contentTypeName } from '../utils/contentTypes';
import { artShape, backdropArt, tinyArtUrl } from '../utils/images';
import { bestLink } from '../utils/openLinks';
import { tintPage } from '../utils/palette';
import { factsOf, shortReason } from '../utils/reasons';
import { plainText, runningTime } from '../utils/text';
import { useCredits, useWatch } from '../utils/useWatch';
import Art from './Art';
import BrandIcon from './BrandIcon';
import ContentFilter from './ContentFilter';
import ExplainPanel from './ExplainPanel';
import Facts from './Facts';
import InteractionButtons from './InteractionButtons';
import MaturityBadge from './MaturityBadge';
import OpenIn from './OpenIn';
import PageBar from './PageBar';
import { Makers, PeopleRow } from './People';
import PersonPage from './PersonPage';
import PosterCard from './PosterCard';
import Sheet from './Sheet';
import StudioPage from './StudioPage';
import AdvisoryBanner from './AdvisoryBanner';
import TitleLogo from './TitleLogo';

/**
 * One title, person or studio, full screen, over the page it was opened from.
 *
 * A modal <dialog> with its own scrolling, so the page behind keeps its place
 * and the browser handles focus and Esc. `onBack` steps back through history.
 */
export default function TitlePage({ item, depth, audience, followed, onFollow, onOpen, onPerson, onStudio, onBack, onNavigate, onSearch, onSetAge, ...rest }) {
  const ref = useRef(null);
  const heading = useRef(null);
  const [scrolled, setScrolled] = useState(false);
  const [overArt, setOverArt] = useState(!item._kind);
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

  // A page opened starts at its top; one returned to is where it was left.
  const places = useRef(new Map());
  const lastDepth = useRef(0);
  useLayoutEffect(() => {
    const returning = depth < lastDepth.current;
    lastDepth.current = depth;
    if (returning || item._focus !== 'similar') {
      ref.current.scrollTo({ top: (returning && places.current.get(item.global_id)) || 0, behavior: 'instant' });
    }
  }, [item.global_id, item._focus, depth]);

  // The bar names the page once its own heading has scrolled away.
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setScrolled(!entry.isIntersecting && entry.boundingClientRect.top < 100), { rootMargin: '-84px 0px 0px 0px' });
    observer.observe(heading.current);
    // And it stays dark for as long as the photograph lies under it.
    const under = new IntersectionObserver(([entry]) => setOverArt(entry.isIntersecting), { rootMargin: '0px 0px -94% 0px' });
    const stage = ref.current.querySelector('.title-stage');
    if (stage) under.observe(stage);
    else setOverArt(false);
    return () => {
      observer.disconnect();
      under.disconnect();
    };
  }, [item.global_id]);

  const page = { heading, audience, onOpen, onSetAge };
  return (
    <dialog ref={ref} className="title-page" aria-label={item.title} onScroll={(event) => { if (event.target === ref.current) places.current.set(item.global_id, ref.current.scrollTop); }}>
      <PageBar name={scrolled ? item.title : ''} overArt={overArt} onBack={onBack} onNavigate={onNavigate} onSearch={onSearch} />
      {item._kind === 'person' ? (
        <PersonPage key={item.global_id} entry={item} following={followed.some((person) => person.ref === item.ref)} onFollow={onFollow} {...page} />
      ) : item._kind === 'studio' ? (
        <StudioPage key={item.global_id} entry={item} {...page} />
      ) : (
        <TitleContent key={item.global_id} item={item} onPerson={onPerson} onStudio={onStudio} {...page} {...rest} />
      )}
    </dialog>
  );
}

function TitleContent({ item, heading, results, query, userId, audience, effectiveAge, similarTypes, advisory, onOpen, onPerson, onStudio, onToast }) {
  const watch = useWatch(item);
  const [trailer, setTrailer] = useState(false);
  const makers = useCredits(item)?.people;
  const wide = backdropArt(item);
  const { year, rating, creators } = factsOf(item);
  const about = plainText(item.description);
  const link = bestLink(item, watch);
  const result = results.find((entry) => entry.global_id === item.global_id);
  const length = watch?.runtime ? runningTime(watch.runtime) : watch?.seasons ? `${watch.seasons} season${watch.seasons > 1 ? 's' : ''}` : '';

  useEffect(() => tintPage(tinyArtUrl(item)), [item]);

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
            {link.logo ? <img src={link.logo} alt="" width="30" height="30" className="-ml-2.5 h-[30px] w-[30px] rounded-[9px]" /> : <span className="-ml-2.5"><BrandIcon name={link.name} size={30} /></span>}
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
          <div className="absolute -inset-px bg-gradient-to-t from-bg from-1% via-[color-mix(in_oklab,var(--bg)_55%,transparent)] to-[color-mix(in_oklab,var(--bg)_35%,transparent)]" aria-hidden="true" />
          <div className="gutter relative flex w-full flex-col items-start gap-x-14 gap-y-8 pb-10 pt-28 md:flex-row md:items-end">
            <div data-stage-art className={`flex-none overflow-hidden rounded-[18px] shadow-[0_40px_90px_-20px_rgb(0_0_0/0.9)] ${artShape(item.content_type) === 'square' ? 'aspect-square w-[min(62vw,340px)]' : 'aspect-[2/3] w-[min(46vw,264px)]'}`}>
              <Art item={item} priority sizes="340px" className="h-full w-full" />
            </div>
            {words}
          </div>
        </header>
      )}

      <div className="gutter relative grid grid-cols-1 gap-16 pb-28 pt-8">
        <section className="grid gap-x-[clamp(2.5rem,6vw,7rem)] gap-y-10 lg:grid-cols-[minmax(0,1fr)_minmax(340px,430px)]">
          <h2 className="sr-only">About</h2>
          <div>
            {result && (
              <p className="mb-5 flex items-start gap-2.5 text-[1.0625rem] font-semibold text-art">
                <Sparkles size={20} className="mt-[3px] flex-none" aria-hidden="true" />
                {shortReason(result, query)}
              </p>
            )}
            {about && <p className="max-w-[68ch] whitespace-pre-line text-lg leading-relaxed text-ink">{about}</p>}
            <div className={result || about ? 'mt-12' : ''}><OpenIn item={item} watch={watch} /></div>
          </div>
          <Facts item={item} watch={watch} makers={makers} onPerson={onPerson} onStudio={onStudio} />
        </section>

        <AdvisoryBanner advisory={advisory} />
        <PeopleRow title="Cast" people={watch?.cast} inset onPerson={onPerson} />
        <Makers people={makers} kind={item.content_type} onPerson={onPerson} />

        <MoreLikeThis item={item} userId={userId} audience={audience} types={similarTypes} onOpen={onOpen} onToast={onToast} />

        {result && (
          <details className="panel p-6 sm:p-8">
            <summary className="flex items-center justify-between gap-4">
              <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">Why it ranked here</h2>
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
        <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">More like this</h2>
        {types.length > 1 && <ContentFilter value={type} onChange={setType} contentTypes={types} label="Kind of title" className="max-w-full overflow-x-auto overflow-y-hidden [scrollbar-width:none]" />}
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
