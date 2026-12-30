import { factsOf } from '../utils/reasons';
import { artShape } from '../utils/images';
import Art from './Art';

function followLight(event) {
  const box = event.currentTarget.getBoundingClientRect();
  event.currentTarget.style.setProperty('--mx', `${event.clientX - box.left}px`);
  event.currentTarget.style.setProperty('--my', `${event.clientY - box.top}px`);
}

const WIDTH = {
  tall: 'w-[clamp(132px,13.2vw,208px)]',
  square: 'w-[clamp(148px,14.4vw,226px)]',
};

/** One picture in a row. `rank` draws its place as a number the picture leans on. */
export default function PosterCard({ item, shape = artShape(item.content_type), rank, fluid = false, onOpen }) {
  const { year, rating, creators } = factsOf(item);
  const film = item.content_type === 'movie' || item.content_type === 'show';
  const caption = film ? [year, rating && rating.toFixed(1)].filter(Boolean).join('  ·  ') : creators[0] || year;

  const art = (
    <Art
      item={item}
      data-art={item.global_id}
      sizes={fluid ? '(min-width: 1024px) 16vw, 44vw' : '(min-width: 1024px) 14vw, 150px'}
      className={`card-art ${shape === 'square' ? 'aspect-square' : 'aspect-[2/3]'}`}
    />
  );

  if (rank) {
    return (
      <button type="button" className="card-link flex items-end" onClick={() => onOpen(item)} onPointerMove={followLight} aria-label={`Number ${rank}: ${item.title}`}>
        <span className="rank-digit mr-[0.02em] text-[clamp(9rem,18vw,18rem)]" aria-hidden="true">{rank}</span>
        <span className="relative block w-[clamp(118px,11.8vw,188px)]">{art}</span>
      </button>
    );
  }

  return (
    <button type="button" className={`card-link ${fluid ? 'w-full' : WIDTH[shape]}`} onClick={() => onOpen(item)} onPointerMove={followLight}>
      {art}
      <span className="mt-3 text-[0.9375rem] font-semibold leading-snug text-ink clamp-1">{item.title}</span>
      {caption && <span className="num text-sm text-ink-faint clamp-1">{caption}</span>}
    </button>
  );
}
