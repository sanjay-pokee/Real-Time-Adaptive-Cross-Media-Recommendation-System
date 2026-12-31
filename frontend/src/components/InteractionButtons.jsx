import { Bookmark, Check, Clock, Eye, Star, ThumbsDown, ThumbsUp } from 'lucide-react';
import { useState } from 'react';
import { postInteraction } from '../api/client';
import { useInteractionState } from '../context/useInteractionState';

const ACTIONS = [
  { type: 'like', icon: ThumbsUp, label: 'Like', done: 'Liked, and kept in your library.' },
  { type: 'bookmark', icon: Bookmark, label: 'Save', done: 'Saved to your library.' },
  { type: 'watch_later', icon: Clock, label: 'Watch later', done: 'On your Watch later list.', only: ['movie', 'show'] },
  { type: 'skip', icon: ThumbsDown, label: 'Not for me', done: 'Noted. You will see less like this.' },
  { type: 'view', icon: Eye, label: 'Mark viewed', done: 'Marked as viewed.' },
  { type: 'complete', icon: Check, label: 'Finished it', done: 'Marked as finished.' },
];
const QUICK = new Set(['like', 'bookmark', 'watch_later', 'skip']);
const FILLED = new Set(['like', 'bookmark', 'skip']);

/** Like, save and the rest. `quick` keeps to those that fit on a result card. */
export default function InteractionButtons({ item, userId, query, onToast, quick = false }) {
  const { active, rating, toggleActive, setRating, noteChange } = useInteractionState(userId, item.global_id);
  const [busy, setBusy] = useState(null);
  const [hovered, setHovered] = useState(0);

  async function send(eventType, eventValue, message, undo) {
    setBusy(eventType);
    try {
      await postInteraction({
        user_id: userId,
        entity_id: item.global_id,
        event_type: eventType,
        event_value: eventValue,
        context: { source: 'frontend', query: query || '' },
        item,
      });
      noteChange();
      if (message) onToast?.({ type: 'success', message });
    } catch {
      undo();
      onToast?.({ type: 'error', message: 'That could not be saved. Check that the engine is running.' });
    } finally {
      setBusy(null);
    }
  }

  function press({ type, done }) {
    if (busy) return;
    const turningOn = !active[type];
    toggleActive(type);
    send(type, 1, turningOn ? done : null, () => toggleActive(type));
  }

  function rate(star) {
    const before = rating;
    setRating(star);
    send('rating', star, `Rated ${star} out of 5.`, () => setRating(before));
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      {ACTIONS.filter(({ type, only }) => (!quick || QUICK.has(type)) && (!only || only.includes(item.content_type))).map((action) => {
        const on = Boolean(active[action.type]);
        const Icon = action.icon;
        return (
          <button
            key={action.type}
            type="button"
            onClick={() => press(action)}
            aria-label={`${action.label}: ${item.title}`}
            aria-pressed={on}
            title={action.label}
            className={`btn btn-icon ${on ? '!bg-none !bg-solid !text-solid-on' : ''}`}
          >
            <Icon size={19} fill={on && FILLED.has(action.type) ? 'currentColor' : 'none'} aria-hidden="true" />
          </button>
        );
      })}
      {!quick && (
        <div role="group" aria-label={`Rate ${item.title}`} className="ml-1 flex" onMouseLeave={() => setHovered(0)}>
          {[1, 2, 3, 4, 5].map((star) => {
            const lit = star <= (hovered || rating);
            return (
              <button
                key={star}
                type="button"
                onMouseEnter={() => setHovered(star)}
                onClick={() => rate(star)}
                disabled={busy === 'rating'}
                aria-label={`${star} out of 5`}
                aria-pressed={star === rating}
                className="flex h-11 w-8 items-center justify-center"
              >
                <Star size={22} fill={lit ? 'currentColor' : 'none'} className={`transition-[color,scale] duration-150 ${lit ? 'text-ink' : 'text-ink-faint'} ${hovered === star ? 'scale-125' : ''}`} aria-hidden="true" />
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
