import { useId } from 'react';
import { setSetting, useSettings } from '../utils/settings';

const [FEWEST, MOST] = [3, 20];

/** How many results a search brings. Kept for the next visit. */
export default function ResultCount() {
  const { topK } = useSettings();
  const id = useId();
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <label htmlFor={id} className="font-semibold">Results per search</label>
        <span className="num text-lg font-bold">{topK}</span>
      </div>
      <input
        id={id}
        type="range"
        className="slider mt-1"
        min={FEWEST}
        max={MOST}
        value={topK}
        style={{ '--fill': `${((topK - FEWEST) / (MOST - FEWEST)) * 100}%` }}
        onChange={(event) => setSetting('topK', Number(event.target.value))}
      />
    </div>
  );
}
