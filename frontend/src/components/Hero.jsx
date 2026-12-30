import { ArrowRight, Pause, Play, Sparkles } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { splitCategories } from '../utils/categories';
import { contentTypeName } from '../utils/contentTypes';
import { artShape, backdropArt, backdropUrlFor, readableUrl, tinyArtUrl } from '../utils/images';
import { tintPage } from '../utils/palette';
import { factsOf } from '../utils/reasons';
import { plainText } from '../utils/text';
import { lookUpWatch, useWatch } from '../utils/useWatch';
import Art from './Art';
import LiquidStage from './LiquidStage';
import MaturityBadge from './MaturityBadge';
import TitleLogo from './TitleLogo';

const SLIDE_MS = 9000;
const stillPreferred = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export default function Hero({ items, onOpen, onSimilar, covered }) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(() => !stillPreferred());
  const [held, setHeld] = useState(false);
  const [visible, setVisible] = useState(true);
  const root = useRef(null);
  const item = items[index % items.length];
  const watch = useWatch(item);
  const running = playing && !held && visible && !covered;
  const next = items[(index + 1) % items.length];

  // Off screen or behind a title page, the slides wait.
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.intersectionRatio > 0.35), { threshold: [0, 0.35, 0.7] });
    observer.observe(root.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => (covered ? undefined : tintPage(tinyArtUrl(item))), [item, covered]);

  // The next photograph and lettering are fetched ahead, so a change never waits.
  useEffect(() => {
    const timer = setTimeout(() => {
      lookUpWatch(next).then((answer) => { if (answer.logo_url) new Image().src = answer.logo_url; });
      if (!backdropArt(next)) return;
      const photo = new Image();
      photo.crossOrigin = 'anonymous';
      photo.fetchPriority = 'low';
      photo.src = readableUrl(backdropUrlFor(next, window.innerWidth));
    }, 1500);
    return () => clearTimeout(timer);
  }, [next]);

  const { year, rating, creators } = factsOf(item);
  const wide = backdropArt(item);
  const facts = [year, contentTypeName(item.content_type), ...splitCategories(item.categories, 2)].filter(Boolean);

  return (
    <section
      ref={root}
      className="hero"
      aria-roledescription="carousel"
      aria-label="Featured today"
      onPointerEnter={(event) => event.pointerType === 'mouse' && setHeld(true)}
      onPointerLeave={() => setHeld(false)}
      onFocus={(event) => event.target.matches(':focus-visible') && setHeld(true)}
      onBlur={() => setHeld(false)}
    >
      <div className="hero-parallax absolute inset-0" data-art={wide ? item.global_id : undefined}>
        <div className="stage-drift absolute inset-0" data-paused={!visible || covered}>
          {wide ? (
            <LiquidStage src={backdropUrlFor(item, window.innerWidth)} preview={wide.preview} />
          ) : (
            <Art item={item} sizes="100vw" priority className="h-full w-full scale-125 opacity-60 blur-3xl saturate-150" />
          )}
        </div>
      </div>
      <div className="scrim-hero" aria-hidden="true" />

      {/* Books and music have no wide photograph, so the cover itself is the picture. */}
      {!wide && (
        <div key={`cover-${item.global_id}`} className="rise pointer-events-none absolute inset-x-0 top-[calc(var(--nav-h)+1svh)] flex justify-center min-[1180px]:inset-x-auto min-[1180px]:right-[calc(var(--gutter)*2.2)] min-[1180px]:top-[calc(var(--nav-h)+3svh)]" aria-hidden="true">
          <Art
            item={item}
            priority
            data-art={item.global_id}
            sizes="(min-width: 1180px) 440px, 280px"
            className={`h-[clamp(200px,33svh,300px)] rounded-[18px] shadow-[0_50px_110px_-20px_rgb(0_0_0/0.9)] min-[1180px]:h-[clamp(280px,50svh,480px)] ${artShape(item.content_type) === 'square' ? 'aspect-square' : 'aspect-[2/3]'}`}
          />
        </div>
      )}

      <div className="gutter absolute inset-x-0 bottom-[clamp(5.5rem,13svh,8.5rem)] flex items-end justify-between gap-10">
        {/* Keyed so each title's words rise in afresh. */}
        <div key={item.global_id} className="rise min-w-0 max-w-[40rem] flex-1" aria-live={running ? 'off' : 'polite'}>
          <TitleLogo title={item.title} logo={watch ? watch.logo_url || '' : null} />
          <p style={{ '--i': 1 }} className="num mt-5 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[0.9375rem] font-semibold text-ink">
            {rating && <span>★ {rating.toFixed(1)}</span>}
            {facts.map((fact) => <span key={fact} className="capitalize text-ink-muted">{fact}</span>)}
            <MaturityBadge minAge={item.audience_min_age} />
          </p>
          <p style={{ '--i': 2 }} className="mt-3 max-w-[36rem] text-[1.0625rem] leading-relaxed text-ink clamp-3">
            {watch?.tagline || plainText(item.description) || creators.join(', ')}
          </p>
          <div style={{ '--i': 3 }} className="mt-7 flex flex-wrap gap-3">
            <button type="button" className="btn btn-primary btn-lg" onClick={() => onOpen(item)}>
              Open <span className="sr-only">{item.title}</span>
              <ArrowRight size={20} aria-hidden="true" />
            </button>
            <button type="button" className="btn btn-lg" onClick={() => onSimilar(item)}>
              <Sparkles size={18} aria-hidden="true" />
              More like this
            </button>
          </div>
        </div>

        <div className="hidden flex-none items-center gap-2.5 min-[1180px]:flex">
          {items.map((entry, position) => {
            const active = entry === item;
            return (
              <button
                key={entry.global_id}
                type="button"
                onClick={() => setIndex(position)}
                aria-label={`Show ${entry.title}`}
                aria-current={active || undefined}
                className={`relative overflow-hidden rounded-[12px] transition-[scale,opacity] duration-300 ${active ? 'scale-110 opacity-100' : 'opacity-60 hover:opacity-100'}`}
              >
                <Art item={entry} wide sizes="120px" className={backdropArt(entry) ? 'aspect-video w-[clamp(78px,6.4vw,122px)]' : 'aspect-[3/4] w-[clamp(54px,4vw,72px)]'} />
                {active && (
                  <span className="absolute inset-x-1.5 bottom-1.5 h-[3px] overflow-hidden rounded-full bg-white/30">
                    <span
                      key={`${index}-${playing}`}
                      className={`block h-full origin-left rounded-full bg-white ${playing ? 'thumb-progress' : ''}`}
                      style={{ '--slide-ms': `${SLIDE_MS}ms` }}
                      data-paused={!running}
                      onAnimationEnd={() => setIndex((current) => (current + 1) % items.length)}
                    />
                  </span>
                )}
              </button>
            );
          })}
          <PauseButton playing={playing} onToggle={() => setPlaying((value) => !value)} />
        </div>
      </div>

      {/* Phones: dots instead of pictures, with the same progress. */}
      <div className="absolute inset-x-0 bottom-14 flex items-center justify-center gap-1 min-[1180px]:hidden">
        {items.map((entry, position) => {
          const active = entry === item;
          return (
            <button key={entry.global_id} type="button" onClick={() => setIndex(position)} aria-label={`Show ${entry.title}`} aria-current={active || undefined} className="flex h-7 items-center px-1">
              <span className={`block h-1.5 overflow-hidden rounded-full bg-white/35 transition-[width] duration-300 ${active ? 'w-9' : 'w-1.5'}`}>
                {active && (
                  <span
                    key={`${index}-${playing}`}
                    className={`block h-full origin-left rounded-full bg-white ${playing ? 'thumb-progress' : ''}`}
                    style={{ '--slide-ms': `${SLIDE_MS}ms` }}
                    data-paused={!running}
                    onAnimationEnd={() => setIndex((current) => (current + 1) % items.length)}
                  />
                )}
              </span>
            </button>
          );
        })}
        <PauseButton playing={playing} onToggle={() => setPlaying((value) => !value)} />
      </div>
    </section>
  );
}

function PauseButton({ playing, onToggle }) {
  const Icon = playing ? Pause : Play;
  return (
    <button type="button" onClick={onToggle} className="btn btn-ghost btn-icon" aria-label={playing ? 'Pause the slides' : 'Play the slides'}>
      <Icon size={17} aria-hidden="true" />
    </button>
  );
}

export function HeroSkeleton() {
  return (
    <div className="hero" aria-hidden="true">
      <div className="gutter absolute inset-x-0 bottom-[clamp(5.5rem,13svh,8.5rem)]">
        <div className="skeleton h-24 w-[min(80%,28rem)]" />
        <div className="skeleton mt-6 h-5 w-[min(90%,36rem)]" />
        <div className="skeleton mt-3 h-5 w-[min(70%,30rem)]" />
      </div>
    </div>
  );
}
