import { artShape } from '../utils/images';
import PosterCard from './PosterCard';
import Track from './Track';

/** A row of titles on a browsing page. */
export default function Row({ row, onOpen, deferred = false }) {
  return (
    <section className={`relative ${deferred ? 'defer' : ''}`} aria-label={row.title}>
      <div className="reveal">
        <Track title={row.title} count={row.items.length}>
          {row.items.map((item, index) => (
            <PosterCard
              key={item.global_id}
              item={item}
              shape={artShape(row.content_type && !row.seed ? row.content_type : item.content_type)}
              rank={row.ranked ? index + 1 : undefined}
              onOpen={onOpen}
            />
          ))}
        </Track>
      </div>
    </section>
  );
}

export function RowSkeleton() {
  return (
    <div className="gutter" aria-hidden="true">
      <div className="skeleton h-7 w-56" />
      <div className="mt-6 flex gap-4 overflow-hidden">
        {Array.from({ length: 9 }, (_, index) => <div key={index} className="skeleton aspect-[2/3] w-[clamp(132px,13.2vw,208px)] flex-none" />)}
      </div>
    </div>
  );
}
