import { LogOut, Monitor, Moon, Sun } from 'lucide-react';
import { ACCOUNTS_ENABLED } from '../api/client';
import { setSetting, useSettings, useSystemDark } from '../utils/settings';
import AccountDialog from './AccountDialog';
import AISignalsPanel from './AISignalsPanel';
import AudienceControls from './AudienceControls';
import Avatar from './Avatar';
import BackendStatus from './BackendStatus';
import PageHeading from './PageHeading';
import ResultCount from './ResultCount';
import UserSelector from './UserSelector';

const THEMES = [
  { value: 'dark', label: 'Dark', icon: Moon },
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'system', label: 'System', icon: Monitor },
];
const SIZES = [{ value: 90, label: 'Small' }, { value: 100, label: 'Normal' }, { value: 112, label: 'Large' }, { value: 125, label: 'Largest' }];

/** How the site looks and what it knows about the person using it, in one place. */
export default function SettingsPage({
  user, audience, onAudience, users, userId, onUser, recent, onForget, topResult, status, onRetry, onLogout, onAccountDeleted,
}) {
  const settings = useSettings();
  const systemDark = useSystemDark();
  const account = user.authType === 'account';

  return (
    <>
      <PageHeading title="Settings" note="Kept in this browser, and used the moment you change them." />
      <div className="gutter mt-10 grid max-w-[calc(76rem+2*var(--gutter))] items-start gap-6 lg:grid-cols-2">
        <div className="grid grid-cols-1 gap-6">
          <Section title="Appearance">
            <fieldset className="m-0 min-w-0 border-0 p-0">
              <legend className="p-0 font-semibold">Theme</legend>
              <div className="mt-3 grid grid-cols-3 gap-3">
                {THEMES.map(({ value, label, icon: Icon }) => (
                  <label key={value} className="theme-card" data-look={value}>
                    <input type="radio" name="theme" className="sr-only" checked={settings.theme === value} onChange={() => setSetting('theme', value)} />
                    <span className="theme-look" aria-hidden="true"><i /><i /><i /></span>
                    <span className="mt-2.5 flex items-center gap-2 font-semibold"><Icon size={17} className="hidden flex-none sm:block" aria-hidden="true" />{label}</span>
                    {value === 'system' && <span className="block text-sm text-ink-muted">Now {systemDark ? 'dark' : 'light'}</span>}
                  </label>
                ))}
              </div>
            </fieldset>
            <fieldset className="m-0 min-w-0 border-0 p-0">
              <legend className="p-0 font-semibold">Text size</legend>
              <div className="mt-3 flex flex-wrap gap-2">
                {SIZES.map(({ value, label }) => (
                  <label key={value} className="pill">
                    <input type="radio" name="text-size" className="sr-only" checked={settings.text === value} onChange={() => setSetting('text', value)} />
                    {label}
                  </label>
                ))}
              </div>
            </fieldset>
            <Toggle label="Colour from the artwork" hint="The page takes its tint from the picture on show" checked={settings.tint} onChange={(on) => setSetting('tint', on)} />
            <Toggle label="Play the front page by itself" hint="Moves to the next featured title every few seconds" checked={settings.autoplay} onChange={(on) => setSetting('autoplay', on)} />
          </Section>

          <Section title="Account">
            <div className="flex items-center gap-3">
              <Avatar user={user} className="h-12 w-12 text-base" />
              <div className="min-w-0">
                <p className="truncate text-lg font-semibold">{user.label}</p>
                <p className="truncate text-ink-muted">{account ? user.email : ACCOUNTS_ENABLED ? 'A shared demo profile. Sign up for one of your own.' : 'A demo profile. What you like and save stays in this browser.'}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              {account && <AccountDialog user={user} onDeleted={onAccountDeleted} className="btn">What is saved, or delete it</AccountDialog>}
              <button type="button" className="btn" onClick={onLogout}><LogOut size={17} aria-hidden="true" /> Log out</button>
              <span className="ml-auto"><BackendStatus status={status} onRetry={onRetry} /></span>
            </div>
          </Section>
        </div>
        <div className="grid grid-cols-1 gap-6">
          <Section title="Age and family">
            <AudienceControls
              age={audience.age}
              safeMode={audience.safeMode}
              onAgeChange={(age) => onAudience({ ...audience, age })}
              onSafeModeChange={(safeMode) => onAudience({ ...audience, safeMode })}
            />
          </Section>

          <Section title="Search and recommendations">
            <ResultCount />
            <div>
              <h3 className="font-semibold">Recommend as</h3>
              <p className="mb-3 text-sm text-ink-muted">Each profile has its own history and library, so the same search ranks differently.</p>
              <UserSelector value={userId} onChange={onUser} users={users} />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <p>
                <span className="block font-semibold">Recent searches</span>
                <span className="block text-sm text-ink-muted">{recent.length ? `${recent.length} kept, shown when the search box is empty` : 'None kept'}</span>
              </p>
              <button type="button" className="btn" disabled={!recent.length} onClick={() => onForget()}>Clear</button>
            </div>
            <AISignalsPanel topResult={topResult} />
          </Section>
        </div>
      </div>
    </>
  );
}

function Section({ title, children }) {
  return (
    <section className="panel min-w-0 p-6 sm:p-8" aria-label={title}>
      <h2 className="display mb-6 text-[clamp(1.35rem,2vw,1.7rem)]">{title}</h2>
      <div className="grid grid-cols-1 gap-7">{children}</div>
    </section>
  );
}

function Toggle({ label, hint, checked, onChange }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-4">
      <span>
        <span className="block font-semibold">{label}</span>
        <span className="block text-sm text-ink-muted">{hint}</span>
      </span>
      <input type="checkbox" className="switch" checked={checked} onChange={(event) => onChange(event.target.checked)} />
    </label>
  );
}
