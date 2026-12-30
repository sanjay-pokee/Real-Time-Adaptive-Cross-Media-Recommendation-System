import { ArrowDown, ArrowUp, Minus } from 'lucide-react';
import { counterfactualRanks, decomposeScore, explainEligibility, explainRank } from '../utils/scoring';

const signed = (value) => `${value >= 0 ? '+' : ''}${value.toFixed(3)}`;

/**
 * The full account of a score: what each signal added, and where the item would
 * have ranked without it.
 *
 * The second part is the useful one. A signal can add many points and move
 * nothing, because every competing item gained as much. The score is a plain
 * weighted sum, so re-ranking without a signal is exact, not an estimate.
 */
export default function ExplainPanel({ item, results, effectiveAge }) {
  const { parts, final } = decomposeScore(item);
  const without = counterfactualRanks(results, item);
  const eligibility = explainEligibility(item, effectiveAge);

  return (
    <div className="grid gap-8 md:grid-cols-2">
      <div>
        <p className="text-ink-muted">{explainRank(item)}{eligibility ? ` It passed the age check first: ${eligibility}.` : ''}</p>
        <div className="mt-6 flex items-baseline justify-between">
          <h3 className="font-semibold">Score</h3>
          <span className="num text-xl font-bold">{final.toFixed(3)}</span>
        </div>
        <div className="track mt-2" aria-hidden="true">
          {parts.filter((part) => part.share > 0).map((part) => (
            <span key={part.key} style={{ width: `${part.share * 100}%`, background: part.color }} />
          ))}
        </div>
        <dl className="m-0 mt-4 grid gap-2 text-[0.9375rem]">
          {parts.map((part) => (
            <div key={part.key} className="flex items-center gap-2.5" title={part.what}>
              <span className="h-2.5 w-2.5 flex-none rounded-full" style={{ background: part.color }} aria-hidden="true" />
              <dt className="min-w-0 flex-1 text-ink-muted">{part.label}</dt>
              <dd className="num m-0 font-semibold">{signed(part.points)}</dd>
            </div>
          ))}
        </dl>
      </div>

      {without.length > 0 && (
        <div>
          <h3 className="font-semibold">Without each signal</h3>
          <p className="mt-1 text-[0.9375rem] text-ink-muted">Where it would have ranked with that signal removed from every result.</p>
          <ul className="m-0 mt-4 grid list-none gap-2 p-0 text-[0.9375rem]">
            {without.map((row) => {
              const Icon = row.delta === 0 ? Minus : row.delta > 0 ? ArrowDown : ArrowUp;
              return (
                <li key={row.key} className="num flex items-center gap-2.5">
                  <span className="h-2.5 w-2.5 flex-none rounded-full" style={{ background: row.color }} aria-hidden="true" />
                  <span className="min-w-0 flex-1 text-ink-muted">{row.label}</span>
                  <span className="text-ink-faint">#{row.actualRank}</span>
                  <Icon size={15} className="text-ink-muted" aria-label="becomes" />
                  <span className="w-8 text-right font-semibold">#{row.counterfactualRank}</span>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
