import { useEffect, useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import GoogleSignInButton from '../components/GoogleSignInButton';
import PosterWall from '../components/PosterWall';
import Wordmark from '../components/Wordmark';
import {
  ACCOUNTS_ENABLED, apiErrorMessage, getAuthConfig, login, loginWithGoogle, signup,
} from '../api/client';
import { accountToSessionUser } from '../utils/session';
import { USERS } from '../utils/users';

const MIN_PASSWORD_LENGTH = 8;

// Real accounts first; the demo personas stay one tab away, because the panel
// demo and the paper's scenarios run on their seeded histories.
const TABS = ACCOUNTS_ENABLED
  ? [
      { value: 'login', label: 'Log in' },
      { value: 'signup', label: 'Sign up' },
      { value: 'demo', label: 'Demo' },
    ]
  : [{ value: 'demo', label: 'Demo' }];

// Six profiles fit the login card, and this screen is where the four verticals
// have to be reachable - `USERS.slice(0, 6)` took the first six, which are all
// entertainment, so the health, industry and finance personas could only be
// found after logging in as someone else. Spread deliberately instead: three
// entertainment tastes, then one persona per new vertical.
const FEATURED_USER_IDS = [
  'user_scifi',
  'user_family',
  'user_music_pop',
  'user_health_caregiver',
  'user_industry_engineer',
  'user_finance_planner',
];

const FEATURED_USERS = FEATURED_USER_IDS
  .map((id) => USERS.find((user) => user.id === id))
  .filter(Boolean);

export default function AuthPage({ onAuth }) {
  const [mode, setMode] = useState(TABS[0].value);
  const [selectedUserId, setSelectedUserId] = useState(USERS[0].id);
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [googleClientId, setGoogleClientId] = useState(null);

  // The Google button appears only when the backend has a client id. If the
  // backend is down this fails quietly; the email form reports it on submit.
  useEffect(() => {
    if (!ACCOUNTS_ENABLED) return undefined;
    let cancelled = false;
    getAuthConfig()
      .then((config) => {
        if (!cancelled) setGoogleClientId(config.google_client_id || null);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => { document.title = 'Nexus'; }, []);

  const selectedUser = useMemo(
    () => USERS.find((user) => user.id === selectedUserId) || USERS[0],
    [selectedUserId]
  );

  function switchMode(value) {
    setMode(value);
    setError('');
    setPassword('');
  }

  function handleDemo(event) {
    event.preventDefault();
    onAuth({ ...selectedUser, authType: 'demo' });
  }

  async function submitAccount(request) {
    setError('');
    setBusy(true);
    try {
      onAuth(accountToSessionUser(await request()));
    } catch (err) {
      setError(apiErrorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  function handleLogin(event) {
    event.preventDefault();
    submitAccount(() => login({ email, password }));
  }

  function handleSignup(event) {
    event.preventDefault();
    if (password.length < MIN_PASSWORD_LENGTH) {
      setError(`Use at least ${MIN_PASSWORD_LENGTH} characters for the password.`);
      return;
    }
    submitAccount(() => signup({ email, password, display_name: name }));
  }

  function handleGoogle(credential) {
    submitAccount(() => loginWithGoogle(credential));
  }

  return (
    <main className="relative flex min-h-[100dvh] flex-col">
      <PosterWall />
      <div className="gutter relative flex h-[var(--nav-h)] flex-none items-center"><Wordmark className="text-[1.9rem]" /></div>

      <div className="gutter relative grid flex-1 items-center gap-12 py-10 lg:grid-cols-[1.15fr_1fr]">
        <div className="rise max-w-[40rem]">
          <h1 className="display text-[clamp(2.6rem,6.4vw,6rem)]">Say what you feel like. It finds it.</h1>
          <p style={{ '--i': 1 }} className="mt-6 max-w-[34rem] text-lg text-ink-muted sm:text-xl">
            Films, shows, books, music and more, found by what you mean and ranked by what you like.
          </p>
        </div>

        <div className="w-full max-w-[29rem] justify-self-center rounded-[30px] bg-surface p-7 shadow-[0_50px_140px_-20px_rgb(0_0_0),inset_0_0_0_1px_var(--line)] sm:p-9 lg:justify-self-end">
          {TABS.length > 1 && (
            <div className="mb-8 flex gap-1 rounded-full bg-white/[0.07] p-1" role="group" aria-label="How to continue">
              {TABS.map(({ value, label }) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => switchMode(value)}
                  aria-pressed={mode === value}
                  className={`h-11 flex-1 rounded-full text-[0.9375rem] font-semibold transition-colors duration-200 ${mode === value ? 'bg-white text-[oklch(16%_0.01_262)]' : 'text-ink-muted hover:text-ink'}`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {mode === 'demo' ? (
            <form onSubmit={handleDemo}>
              <h2 className="display text-[1.9rem]">Try it as someone</h2>
              <p className="mt-2 text-ink-muted">Each profile has its own history, so each gets its own recommendations. No account needed.</p>
              <div role="radiogroup" aria-label="Demo profile" className="-mx-3 mt-6 grid">
                {FEATURED_USERS.map((user) => (
                  <label key={user.id} className="flex cursor-pointer items-center gap-4 rounded-2xl px-3 py-2.5 transition-colors hover:bg-white/[0.06] has-[:checked]:bg-white/[0.12]">
                    <input type="radio" name="profile" value={user.id} checked={selectedUserId === user.id} onChange={() => setSelectedUserId(user.id)} className="sr-only" />
                    <span className="flex h-10 w-10 flex-none items-center justify-center rounded-full text-sm font-bold text-white" style={{ background: user.accent }} aria-hidden="true">{user.initials}</span>
                    <span className="flex-1 font-semibold">{user.label}</span>
                    <span className={`h-5 w-5 flex-none rounded-full transition-[box-shadow] duration-200 ${selectedUserId === user.id ? 'shadow-[inset_0_0_0_6px_var(--ink)]' : 'shadow-[inset_0_0_0_2px_var(--line-strong)]'}`} aria-hidden="true" />
                  </label>
                ))}
              </div>
              <button type="submit" className="btn btn-primary btn-lg mt-6 w-full">Continue <ArrowRight size={20} aria-hidden="true" /></button>
            </form>
          ) : (
            <form onSubmit={mode === 'login' ? handleLogin : handleSignup} className="grid gap-5">
              <div>
                <h2 className="display text-[1.9rem]">{mode === 'login' ? 'Welcome back' : 'Create your account'}</h2>
                <p className="mt-2 text-ink-muted">
                  {mode === 'login' ? 'Your likes and ratings are where you left them.' : 'What you like, rate or skip is saved and shapes what you see next.'}
                </p>
              </div>

              {googleClientId && (
                <>
                  <GoogleSignInButton
                    clientId={googleClientId}
                    text={mode === 'login' ? 'signin_with' : 'signup_with'}
                    onCredential={handleGoogle}
                    onError={setError}
                  />
                  <div className="flex items-center gap-4 text-sm text-ink-faint">
                    <span className="h-px flex-1 bg-line" />or with email<span className="h-px flex-1 bg-line" />
                  </div>
                </>
              )}

              {mode === 'signup' && (
                <Labelled label="Name">
                  <input name="name" value={name} onChange={(event) => setName(event.target.value)} className="field w-full px-4" autoComplete="name" maxLength={120} required />
                </Labelled>
              )}
              <Labelled label="Email">
                <input type="email" name="email" value={email} onChange={(event) => setEmail(event.target.value)} className="field w-full px-4" placeholder="you@example.com" autoComplete="username" maxLength={254} required />
              </Labelled>
              <Labelled label="Password" hint={mode === 'signup' ? `At least ${MIN_PASSWORD_LENGTH} characters` : ''}>
                <input
                  type="password"
                  name="password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  className="field w-full px-4"
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  maxLength={128}
                  required
                />
              </Labelled>

              {error && <p role="alert" className="rounded-2xl bg-[color-mix(in_oklab,var(--bad)_16%,transparent)] px-4 py-3 font-medium text-bad">{error}</p>}

              <button type="submit" disabled={busy} className="btn btn-primary btn-lg w-full">
                {busy ? 'One moment…' : mode === 'login' ? 'Log in' : 'Create account'}
              </button>

              {/* Said before anyone hands over an email, not after. */}
              <p className="text-sm text-ink-faint">
                We save your name, email and what you like, rate, skip or open, only to tune your results. Nothing is
                shared or sold, and you can delete all of it from your account menu.
              </p>
            </form>
          )}
        </div>
      </div>
    </main>
  );
}

function Labelled({ label, hint, children }) {
  return (
    <label className="block">
      <span className="mb-2 flex items-baseline justify-between"><span className="font-semibold">{label}</span>{hint && <span className="text-sm text-ink-faint">{hint}</span>}</span>
      {children}
    </label>
  );
}
