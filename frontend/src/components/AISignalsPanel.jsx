import { ChevronDown } from 'lucide-react';
import { SIGNALS } from '../utils/scoring';

/** The ranking signals, and which of them are at work in the top result right now. */
export default function AISignalsPanel({ topResult }) {
  const rows = SIGNALS.map((signal) => {
    const value = Number(topResult?.[signal.field] || 0);
    return { ...signal, value, live: Number.isFinite(value) && value !== 0 };
  });
  const live = rows.filter((row) => row.live).length;

  return (
    <details className="panel-flat">
      <summary className="flex items-center gap-3 px-4 py-3.5 font-semibold">
        <span className="flex-1">How ranking works</span>
        {topResult && <span className="num text-sm font-medium text-ink-muted">{live} of {rows.length} signals in use</span>}
        <ChevronDown size={18} className="chevron text-ink-muted" aria-hidden="true" />
      </summary>
      <div className="grid gap-4 px-4 pb-5 pt-1 text-sm">
        <p className="text-ink-muted">
          BGE-small embeddings find the candidates in Qdrant. Each signal then adds weighted points to the final score.
        </p>
        {rows.map(({ key, label, color, weight, what, whyOff, value, live: on }) => (
          <div key={key} className={on || !topResult ? '' : 'opacity-60'}>
            <p className="flex items-center gap-2 font-semibold">
              <span className="h-2 w-2 rounded-full" style={{ background: color }} aria-hidden="true" />
              {label}
              <span className="num font-normal text-ink-faint">× {weight.toFixed(2)}</span>
              {on && <span className="num ml-auto">{value.toFixed(3)}</span>}
            </p>
            <p className="mt-0.5 text-ink-muted">{on || !topResult ? what : whyOff}</p>
          </div>
        ))}
        <p className="border-t border-line pt-4 text-ink-muted">
          <span className="font-semibold text-ink">Profile.</span> Genres and types learned from what you like, save and rate are added last.
        </p>
      </div>
    </details>
  );
}
