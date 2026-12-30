import { useEffect, useMemo, useState } from 'react';
import { getBrowse } from '../api/client';
import Art from './Art';

const COLUMNS = 7;
const PER_COLUMN = 6;

/** Drifting columns of real covers behind the sign-in page. Decoration: without the engine it is simply dark. */
export default function PosterWall() {
  const [items, setItems] = useState([]);

  useEffect(() => {
    let current = true;
    getBrowse({ type: null, age: null, safeMode: false })
      .then((data) => {
        if (!current) return;
        const tall = data.rows.filter((row) => ['movie', 'show', 'book'].includes(row.content_type)).flatMap((row) => row.items);
        setItems([...new Map(tall.map((item) => [item.global_id, item])).values()]);
      })
      .catch(() => {});
    return () => { current = false; };
  }, []);

  const columns = useMemo(
    () => Array.from({ length: COLUMNS }, (_, column) => items.filter((_item, index) => index % COLUMNS === column).slice(0, PER_COLUMN)),
    [items],
  );

  return (
    <div className="absolute inset-0 overflow-hidden" aria-hidden="true">
      <div className="wall opacity-80">
        {columns.map((column, index) => (
          <div key={index} className="wall-column">
            {column.map((item) => <Art key={item.global_id} item={item} sizes="16vw" className="aspect-[2/3] w-full rounded-[16px]" />)}
          </div>
        ))}
      </div>
      <div className="absolute inset-0 bg-[linear-gradient(to_right,var(--bg)_4%,oklch(12%_0.008_262/0.66)_45%,oklch(12%_0.008_262/0.3)),linear-gradient(to_top,var(--bg),transparent_40%,transparent_70%,var(--bg))]" />
    </div>
  );
}
