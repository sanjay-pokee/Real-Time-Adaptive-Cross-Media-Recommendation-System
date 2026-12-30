import { factsOf } from '../utils/reasons';
import { useWatch } from '../utils/useWatch';
import Art from './Art';

/** A film or show as a wide still with its own lettering on it. */
export default function WideCard({ item, onOpen }) {
  const watch = useWatch(item);
  const { year, rating } = factsOf(item);
  return (
    <button type="button" className="card-link w-[clamp(236px,24vw,376px)]" onClick={() => onOpen(item)}>
      <Art item={item} wide data-art={item.global_id} sizes="(min-width: 1024px) 24vw, 240px" className="card-art aspect-video">
        {watch?.logo_url && (
          <span className="absolute inset-0 flex items-end bg-gradient-to-t from-black/70 via-black/5 to-transparent p-[6%]" aria-hidden="true">
            <img src={watch.logo_url} alt="" loading="lazy" className="max-h-[42%] max-w-[62%] object-contain object-left-bottom drop-shadow-[0_2px_10px_rgb(0_0_0/0.7)]" />
          </span>
        )}
      </Art>
      <span className="mt-3 text-[0.9375rem] font-semibold leading-snug text-ink clamp-1">{item.title}</span>
      <span className="num text-sm text-ink-faint clamp-1">{[year, rating && rating.toFixed(1)].filter(Boolean).join('  ·  ')}</span>
    </button>
  );
}
