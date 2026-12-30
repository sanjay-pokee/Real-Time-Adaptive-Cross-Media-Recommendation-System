import { useEffect, useState } from 'react';
import Home from './pages/Home';
import AuthPage from './pages/AuthPage';
import OnboardingPage from './pages/OnboardingPage';
import { InteractionProvider } from './context/InteractionContext';
import { getMe, logout } from './api/client';
import { accountToSessionUser, markOnboarded, needsOnboarding } from './utils/session';
import { resetPlace } from './utils/usePlace';

const SESSION_KEY = 'nexus_demo_session';

/**
 * Read the saved session synchronously.
 *
 * This must not happen in an effect: doing so renders the auth screen first and
 * then immediately swaps it out, which reintroduces the mount/unmount race this
 * component exists to avoid.
 */
function readSession() {
  try {
    const saved = window.localStorage.getItem(SESSION_KEY);
    return saved ? JSON.parse(saved) : null;
  } catch {
    return null;
  }
}

function saveSession(user) {
  try {
    if (user) window.localStorage.setItem(SESSION_KEY, JSON.stringify(user));
    else window.localStorage.removeItem(SESSION_KEY);
  } catch {
    /* storage unavailable - the session still lives in memory */
  }
}

/**
 * The auth <-> app swap is a plain conditional render, deliberately.
 *
 * Wrapping it in AnimatePresence made the page transition depend on framer
 * motion reporting an exit animation complete, and under React StrictMode that
 * callback does not always fire - which left either the login screen or the
 * logged-in app stuck on screen permanently. Each page animates its own content
 * in on mount, so the entrance still feels alive with no exit to coordinate.
 */
export default function App() {
  const [sessionUser, setSessionUser] = useState(readSession);

  // For a real account the saved copy is only a hint: the cookie behind it
  // may have expired or been logged out elsewhere. The app renders from the
  // hint, so there is no flash of the login screen, and the server confirms
  // it here. Only a 401 logs out; a backend that is down is not a logout.
  useEffect(() => {
    if (readSession()?.authType !== 'account') return undefined;
    let cancelled = false;
    getMe()
      .then((account) => {
        if (cancelled) return;
        const user = accountToSessionUser(account);
        setSessionUser(user);
        saveSession(user);
      })
      .catch((error) => {
        if (cancelled || error?.response?.status !== 401) return;
        setSessionUser(null);
        saveSession(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function handleAuth(user) {
    resetPlace();
    setSessionUser(user);
    saveSession(user);
  }

  function handleLogout() {
    // Fire and forget: the local session ends either way, and a failed call
    // only leaves a server-side row that expires on its own.
    if (sessionUser?.authType === 'account') logout().catch(() => {});
    setSessionUser(null);
    saveSession(null);
  }

  // The server has already ended the session and cleared the cookie.
  function handleAccountDeleted() {
    setSessionUser(null);
    saveSession(null);
  }

  // Also called by "Skip for now", with zero: either way the step is done.
  function handleOnboarded(picked) {
    markOnboarded(sessionUser.id);
    const user = { ...sessionUser, interactionCount: (sessionUser.interactionCount || 0) + picked };
    setSessionUser(user);
    saveSession(user);
  }

  return (
    <InteractionProvider>
      {!sessionUser ? (
        <AuthPage onAuth={handleAuth} />
      ) : needsOnboarding(sessionUser) ? (
        <OnboardingPage user={sessionUser} onDone={handleOnboarded} />
      ) : (
        <Home
          authenticatedUser={sessionUser}
          onLogout={handleLogout}
          onAccountDeleted={handleAccountDeleted}
        />
      )}
    </InteractionProvider>
  );
}
