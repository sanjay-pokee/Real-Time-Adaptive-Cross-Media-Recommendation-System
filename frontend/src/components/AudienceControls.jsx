import { useId } from 'react';

const TEEN_CEILING = 13;
const SAFE_AGE = 7;

/** What the engine lets a viewer of this age see. Mirrors maturity_levels in config/domains.yaml. */
function ceilingLabel({ age, safeMode }) {
  const effective = safeMode ? SAFE_AGE : age ?? TEEN_CEILING;
  const level = [21, 18, 16, 13, 7].find((floor) => effective >= floor);
  return level ? `Titles up to ${level}+` : 'All-ages titles only';
}

/**
 * Who the engine is answering for, mirroring backend/audience.py. A viewer with
 * no age is not treated as an adult: they are kept to titles suitable from 13.
 */
export default function AudienceControls({ age, onAgeChange, safeMode, onSafeModeChange }) {
  const id = useId();
  const known = age !== null;
  const shown = known ? age : TEEN_CEILING;
  return (
    <div className="grid gap-5">
      <div>
        <div className="flex items-baseline justify-between">
          <label htmlFor={id} className="font-semibold">Your age</label>
          <span className="num text-lg font-bold">{known ? age : 'Not set'}</span>
        </div>
        <input
          id={id}
          type="range"
          className="slider mt-1"
          min={3}
          max={80}
          value={shown}
          style={{ '--fill': `${((shown - 3) / 77) * 100}%` }}
          onChange={(event) => onAgeChange(Number(event.target.value))}
        />
      </div>
      <label className="flex cursor-pointer items-center justify-between gap-4">
        <span>
          <span className="block font-semibold">Family mode</span>
          <span className="block text-sm text-ink-muted">Only titles a 7-year-old can watch, whatever your age</span>
        </span>
        <input type="checkbox" className="switch" checked={safeMode} onChange={(event) => onSafeModeChange(event.target.checked)} />
      </label>
      <p className="panel-flat px-4 py-3 text-[0.9375rem]">
        <span className="font-semibold">{ceilingLabel({ age, safeMode })}.</span>{' '}
        <span className="text-ink-muted">Anything above is left out of the search itself, so it can never be recommended.</span>
      </p>
      {known && <button type="button" className="btn btn-ghost -mt-2 justify-self-start !px-0" onClick={() => onAgeChange(null)}>Forget my age</button>}
    </div>
  );
}
