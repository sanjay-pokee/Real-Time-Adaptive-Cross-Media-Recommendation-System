import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Check } from 'lucide-react';
import { apiErrorMessage, getStarterItems, postInteraction } from '../api/client';
import AgeDialog from '../components/AgeDialog';
import Art from '../components/Art';
import Wordmark from '../components/Wordmark';
import { artShape } from '../utils/images';
import { readAudience, saveAudience, viewerKey } from '../utils/viewer';

const MIN_PICKS = 3;

const GROUPS = [
  ['movie', 'Films'],
  ['show', 'Shows'],
  ['book', 'Books'],
  ['music', 'Music'],
];

/**
 * "Pick a few things you like", shown once to a new account before Home.
 *
 * A new account has no history: LightGCN has never seen it and its EMA taste
 * vector is empty, so its first results would be the same as anyone's. Each
 * pick is saved as an ordinary like, which seeds both the taste vector and
 * the interaction log the graph is later trained on.
 */
export default function OnboardingPage({ user, onDone }) {
  // null while loading, so "no picks available" is distinguishable from "not yet".
  const [items, setItems] = useState(null);
  const [picked, setPicked] = useState(() => new Set());
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);
  const [asked, setAsked] = useState(() => readAudience(viewerKey(user)) !== null);

  useEffect(() => {
    let cancelled = false;
    getStarterItems()
      .then((data) => {
        if (!cancelled) setItems(data.items || []);
      })
      .catch((err) => {
        if (cancelled) return;
        setItems([]);
        setError(apiErrorMessage(err, 'Could not load the picks.'));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const groups = useMemo(
    () =>
      GROUPS.map(([type, label]) => [label, (items || []).filter((item) => item.content_type === type)])
        .filter(([, entries]) => entries.length > 0),
    [items],
  );

  function toggle(globalId) {
    setPicked((current) => {
      const next = new Set(current);
      if (next.has(globalId)) next.delete(globalId);
      else next.add(globalId);
      return next;
    });
  }

  async function finish() {
    setSaving(true);
    setError(null);
    try {
      // One at a time, not in parallel: each like also updates the taste
      // vector, a read-modify-write that concurrent requests could interleave.
      for (const globalId of picked) {
        await postInteraction({
          user_id: user.id,
          entity_id: globalId,
          event_type: 'like',
          context: { source: 'onboarding' },
        });
      }
      onDone(picked.size);
    } catch (err) {
      setError(apiErrorMessage(err, 'Could not save your picks. Try again.'));
      setSaving(false);
    }
  }

  const firstName = String(user.label || '').split(' ')[0];
  const remaining = Math.max(0, MIN_PICKS - picked.size);

  return (
    <div className="relative min-h-screen">
      <div className="ambience" aria-hidden="true" />
      <main className="gutter mx-auto max-w-[1500px] pb-40">
        <div className="flex h-[var(--nav-h)] items-center"><Wordmark /></div>
        <header className="rise max-w-3xl pt-8">
          <h1 className="display text-[clamp(2.3rem,5vw,4.4rem)]">{firstName ? `${firstName}, what` : 'What'} do you already love?</h1>
          <p style={{ '--i': 1 }} className="mt-5 max-w-2xl text-lg text-ink-muted">
            Pick at least {MIN_PICKS}. They are saved as likes, so your very first results are already yours.
          </p>
        </header>

        {items === null && <p className="mt-10 text-ink-muted" role="status">Loading…</p>}

        {groups.map(([label, entries]) => (
          <section key={label} className="mt-14">
            <h2 className="display text-2xl">{label}</h2>
            <div className="mt-5 grid grid-cols-2 gap-x-5 gap-y-8 sm:grid-cols-4 lg:grid-cols-6">
              {entries.map((item) => (
                <PickCard key={item.global_id} item={item} selected={picked.has(item.global_id)} onToggle={() => toggle(item.global_id)} />
              ))}
            </div>
          </section>
        ))}
      </main>

      {/* Fixed, so the count and Continue stay in reach while scrolling the pictures. */}
      <div className="fixed inset-x-0 bottom-0 z-30 bg-gradient-to-t from-bg via-[color-mix(in_oklab,var(--bg)_94%,transparent)] to-transparent pb-5 pt-16">
        <div className="gutter mx-auto flex max-w-[1500px] flex-wrap items-center gap-3">
          <p className="num min-w-0 flex-1 text-lg font-semibold" aria-live="polite">
            {error
              ? <span role="alert" className="text-bad">{error}</span>
              : remaining > 0 ? `${picked.size} of ${MIN_PICKS} picked` : `${picked.size} picked`}
          </p>
          <button type="button" onClick={() => onDone(0)} disabled={saving} className="btn btn-ghost">Skip for now</button>
          <button type="button" onClick={finish} disabled={saving || remaining > 0} className="btn btn-primary btn-lg">
            {saving ? 'Saving…' : 'Continue'} <ArrowRight size={20} aria-hidden="true" />
          </button>
        </div>
      </div>

      <AgeDialog
        open={!asked}
        onAnswer={(age) => {
          saveAudience(viewerKey(user), { age, safeMode: false });
          setAsked(true);
        }}
      />
    </div>
  );
}

function PickCard({ item, selected, onToggle }) {
  return (
    <button type="button" onClick={onToggle} aria-pressed={selected} className="card-link w-full">
      <Art
        item={item}
        sizes="(min-width: 1024px) 15vw, 45vw"
        className={`card-art ${artShape(item.content_type) === 'square' ? 'aspect-square' : 'aspect-[2/3]'} ${selected ? '!scale-95 outline outline-[3px] outline-offset-4 outline-ink' : ''}`}
      >
        {selected && (
          <span className="absolute right-3 top-3 z-10 flex h-9 w-9 items-center justify-center rounded-full bg-ink text-bg"><Check size={20} strokeWidth={3} aria-hidden="true" /></span>
        )}
      </Art>
      <span className="mt-3 text-[0.9375rem] font-semibold leading-snug clamp-1">{item.title}</span>
      <span className="block text-sm capitalize text-ink-faint">{item.genre}</span>
    </button>
  );
}
