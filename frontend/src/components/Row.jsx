import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { artShape } from '../utils/images';
import PosterCard from './PosterCard';

/** A row of pictures that scrolls sideways by touch, wheel, keyboard or its arrows. */
export default function Row({ row, onOpen, deferred = false }) {
  const track = useRef(null);
  const [ends, setEnds] = useState({ start: true, end: false });

  useEffect(() => {
    const node = track.current;
    let frame = 0;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const start = node.scrollLeft < 8;
        const end = node.scrollLeft + node.clientWidth > node.scrollWidth - 8;
        setEnds((current) => (current.start === start && current.end === end ? current : { start, end }));
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    node.addEventListener('scroll', measure, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      node.removeEventListener('scroll', measure);
    };
  }, [row.items.length]);

  const page = (direction) => track.current.scrollBy({ left: direction * track.current.clientWidth * 0.82 });

  return (
    <section className={`relative ${deferred ? 'defer' : ''}`} aria-label={row.title}>
      <div className="reveal">
        <div className="gutter flex items-end justify-between gap-4">
          <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">{row.title}</h2>
          <div className="hidden gap-2 [@media(hover:hover)]:flex">
            <button type="button" className="btn btn-icon" aria-label={`Scroll ${row.title} back`} disabled={ends.start} onClick={() => page(-1)}>
              <ChevronLeft size={20} aria-hidden="true" />
            </button>
            <button type="button" className="btn btn-icon" aria-label={`Scroll ${row.title} forward`} disabled={ends.end} onClick={() => page(1)}>
              <ChevronRight size={20} aria-hidden="true" />
            </button>
          </div>
        </div>
        <div ref={track} className="row-track">
          {row.items.map((item, index) => (
            <PosterCard
              key={item.global_id}
              item={item}
              shape={artShape(row.seed ? item.content_type : row.content_type)}
              rank={row.ranked ? index + 1 : undefined}
              onOpen={onOpen}
            />
          ))}
        </div>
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
