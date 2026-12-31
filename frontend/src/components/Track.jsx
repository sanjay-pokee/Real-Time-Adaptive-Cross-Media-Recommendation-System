import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

/** A titled row that scrolls sideways by touch, wheel, keyboard or its arrows. `onAll` opens everything in it as a page. */
export default function Track({ title, count, inset = false, className = '', onAll, children }) {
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
  }, [count]);

  const page = (direction) => track.current.scrollBy({ left: direction * track.current.clientWidth * 0.82 });
  const fits = ends.start && ends.end;

  return (
    <>
      <div className={`flex min-h-[44px] items-end justify-between gap-4 ${inset ? '' : 'gutter'}`}>
        <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">{title}</h2>
        <div className="flex flex-none items-center gap-2">
          {onAll && <button type="button" className="btn" onClick={onAll}>View all <span className="sr-only">{title}</span></button>}
          {!fits && (
            <div className="hidden gap-2 [@media(hover:hover)]:flex">
              <button type="button" className="btn btn-icon" aria-label={`Scroll ${title} back`} disabled={ends.start} onClick={() => page(-1)}>
                <ChevronLeft size={20} aria-hidden="true" />
              </button>
              <button type="button" className="btn btn-icon" aria-label={`Scroll ${title} forward`} disabled={ends.end} onClick={() => page(1)}>
                <ChevronRight size={20} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      </div>
      {/* `inset`: the page around it already has the gutter, and the row runs out through it. */}
      <div ref={track} className={`row-track ${inset ? '-mx-[var(--gutter)]' : ''} ${className}`}>{children}</div>
    </>
  );
}
