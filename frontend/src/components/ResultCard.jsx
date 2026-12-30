import { Sparkles } from 'lucide-react';
import { contentTypeName } from '../utils/contentTypes';
import { backdropArt } from '../utils/images';
import { factsOf, shortReason } from '../utils/reasons';
import { plainText } from '../utils/text';
import Art from './Art';
import InteractionButtons from './InteractionButtons';
import MaturityBadge from './MaturityBadge';

function Facts({ item, className = '' }) {
  const { year, rating, creators } = factsOf(item);
  return (
    <p className={`num flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.9375rem] text-ink-muted ${className}`}>
      <span className="capitalize">{contentTypeName(item.content_type)}</span>
      {year && <span>{year}</span>}
      {rating && <span className="font-semibold text-ink">★ {rating.toFixed(1)}</span>}
      {!item.backdrop_url && creators[0] && <span className="max-w-[16rem] truncate">{creators[0]}</span>}
      <MaturityBadge minAge={item.audience_min_age} />
    </p>
  );
}

/** A film's wide photo fills the frame; anything else stands whole on its own blurred colours. */
function WideArt({ item, sizes, priority, className }) {
  if (backdropArt(item)) {
    return <Art item={item} wide preview={priority} priority={priority} sizes={sizes} data-art={item.global_id} className={`card-art ${className}`} />;
  }
  return (
    <span className={`card-art art-frame block ${className}`} data-art={item.global_id}>
      <Art item={item} sizes="120px" className="!absolute inset-0 scale-125 opacity-70 blur-2xl saturate-150" />
      <span className="absolute inset-0 flex items-center justify-center p-[5%]">
        <Art
          item={item}
          sizes="240px"
          priority={priority}
          className={`h-full rounded-[10px] shadow-[0_18px_40px_-10px_rgb(0_0_0/0.8)] ${['movie', 'show', 'book', 'finance'].includes(item.content_type) ? 'aspect-[2/3]' : 'aspect-square'}`}
        />
      </span>
    </span>
  );
}

function followLight(event) {
  const box = event.currentTarget.getBoundingClientRect();
  event.currentTarget.style.setProperty('--mx', `${event.clientX - box.left}px`);
  event.currentTarget.style.setProperty('--my', `${event.clientY - box.top}px`);
}

/** The best answer, set large: the engine's claim is that this one is it. */
export function LeadResult({ item, query, userId, onOpen, onSimilar, onToast }) {
  return (
    <article className="grid items-center gap-x-12 gap-y-7 lg:grid-cols-[1.35fr_1fr]">
      <button type="button" className="card-link w-full" onClick={() => onOpen(item)} onPointerMove={followLight} aria-label={`Open ${item.title}`}>
        <WideArt item={item} priority sizes="(min-width: 1024px) 56vw, 94vw" className="aspect-video !rounded-[22px]" />
      </button>
      <div className="rise min-w-0">
        <h2 className={`display ${item.title.length > 60 ? 'text-[clamp(1.4rem,2.1vw,2rem)] !leading-tight' : 'text-[clamp(2rem,3.6vw,3.5rem)]'}`}>
          <button type="button" className="text-left" onClick={() => onOpen(item)}><span className="clamp-3">{item.title}</span></button>
        </h2>
        <Facts item={item} className="mt-4" />
        <p className="mt-4 flex items-start gap-2.5 font-semibold" style={{ color: 'var(--art)', '--i': 1 }}>
          <Sparkles size={18} className="mt-[3px] flex-none" aria-hidden="true" />
          {shortReason(item, query)}
        </p>
        {item.description && <p style={{ '--i': 2 }} className="mt-4 text-[1.0625rem] leading-relaxed text-ink-muted clamp-4">{plainText(item.description)}</p>}
        <div style={{ '--i': 3 }} className="mt-7 flex flex-wrap items-center gap-3">
          <button type="button" className="btn btn-primary" onClick={() => onOpen(item)}>Open</button>
          <button type="button" className="btn" onClick={() => onSimilar(item)}>More like this</button>
          <InteractionButtons item={item} userId={userId} query={query} onToast={onToast} quick />
        </div>
      </div>
    </article>
  );
}

export function ResultCard({ item, index, query, userId, onOpen, onToast }) {
  return (
    <article className="flex min-w-0 flex-col" style={{ '--i': index }}>
      <button type="button" className="card-link w-full" onClick={() => onOpen(item)} onPointerMove={followLight} aria-label={`Open ${item.title}`}>
        <WideArt item={item} sizes="(min-width: 1280px) 30vw, (min-width: 640px) 46vw, 94vw" className="aspect-video" />
      </button>
      <div className="mt-4 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-lg font-bold leading-snug">
            <button type="button" className="text-left" onClick={() => onOpen(item)}><span className="clamp-2">{item.title}</span></button>
          </h3>
          <Facts item={item} className="mt-1" />
        </div>
      </div>
      <p className="mt-2 text-[0.9375rem] text-ink-muted clamp-2">{shortReason(item, query)}</p>
      <div className="mt-3"><InteractionButtons item={item} userId={userId} query={query} onToast={onToast} quick /></div>
    </article>
  );
}

export function ResultsSkeleton() {
  return (
    <div role="status" aria-label="Searching">
      <div className="grid items-center gap-12 lg:grid-cols-[1.35fr_1fr]">
        <div className="skeleton aspect-video !rounded-[22px]" />
        <div>
          <div className="skeleton h-14 w-4/5" />
          <div className="skeleton mt-5 h-5 w-2/3" />
          <div className="skeleton mt-8 h-24 w-full" />
        </div>
      </div>
      <div className="mt-14 grid gap-x-6 gap-y-11 sm:grid-cols-2 xl:grid-cols-3">
        {[0, 1, 2].map((n) => <div key={n} className="skeleton aspect-video" />)}
      </div>
    </div>
  );
}
