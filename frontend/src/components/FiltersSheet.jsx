import { LogOut } from 'lucide-react';
import AISignalsPanel from './AISignalsPanel';
import AudienceControls from './AudienceControls';
import BackendStatus from './BackendStatus';
import Sheet from './Sheet';
import UserSelector from './UserSelector';

/** Everything that changes what is recommended, off the page until it is wanted. */
export default function FiltersSheet({
  open, onClose, audience, onAudience, domains, domain, onDomain, topK, onTopK,
  users, userId, onUser, topResult, status, onRetry, onLogout,
}) {
  return (
    <Sheet open={open} onClose={onClose} title="Filters" side>
      <div className="grid gap-9 px-6 pb-10 pt-3">
        <AudienceControls
          age={audience.age}
          safeMode={audience.safeMode}
          onAgeChange={(age) => onAudience({ ...audience, age })}
          onSafeModeChange={(safeMode) => onAudience({ ...audience, safeMode })}
        />

        <section>
          <h3 className="font-semibold">Search in</h3>
          <div role="radiogroup" aria-label="Search in" className="mt-3 flex flex-wrap gap-2">
            {[{ name: null, label: 'Everything' }, ...domains].map(({ name, label }) => (
              <button key={String(name)} type="button" role="radio" aria-checked={domain === name} className="pill" onClick={() => onDomain(name)}>{label}</button>
            ))}
          </div>
        </section>

        <section>
          <div className="flex items-baseline justify-between">
            <label htmlFor="result-count" className="font-semibold">Results per search</label>
            <span className="num text-lg font-bold">{topK}</span>
          </div>
          <input
            id="result-count"
            type="range"
            className="slider mt-1"
            min={3}
            max={20}
            value={topK}
            style={{ '--fill': `${((topK - 3) / 17) * 100}%` }}
            onChange={(event) => onTopK(Number(event.target.value))}
          />
        </section>

        <section>
          <h3 className="font-semibold">Recommend as</h3>
          <p className="mb-3 text-sm text-ink-muted">Each profile has its own history, so the same search ranks differently.</p>
          <UserSelector value={userId} onChange={onUser} users={users} />
        </section>

        <AISignalsPanel topResult={topResult} />

        <div className="flex items-center justify-between">
          <BackendStatus status={status} onRetry={onRetry} />
          <button type="button" className="btn btn-ghost" onClick={onLogout}><LogOut size={17} aria-hidden="true" /> Log out</button>
        </div>
      </div>
    </Sheet>
  );
}
