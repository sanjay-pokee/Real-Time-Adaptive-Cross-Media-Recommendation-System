import { ArrowLeft } from 'lucide-react';
import { useState } from 'react';
import Sheet from './Sheet';

// Asked only of someone under 18. The age kept is the oldest of each band's floor.
const YOUNGER = [
  { label: '16 or 17', age: 16 },
  { label: '13 to 15', age: 13 },
  { label: '7 to 12', age: 7 },
  { label: 'Under 7', age: 5 },
];

/**
 * "Are you 18 or older?", asked once per person and remembered.
 *
 * `onAnswer(age)` gets a number, or null when they would rather not say; the
 * engine then keeps to titles suitable from 13, exactly as before this existed.
 */
export default function AgeDialog({ open, onAnswer }) {
  const [younger, setYounger] = useState(false);

  function answer(age) {
    setYounger(false);
    onAnswer(age);
  }

  return (
    <Sheet open={open} onClose={() => open && answer(null)} title="Your age" header={false} outsideCloses={false}>
      <div className="p-7 text-center sm:p-10">
        <h2 className="display text-[clamp(1.75rem,5vw,2.4rem)]">{younger ? 'How old are you?' : 'Are you 18 or older?'}</h2>
        <p className="mx-auto mt-3 max-w-sm text-ink-muted">
          {younger
            ? 'You will only be shown titles rated for your age.'
            : 'Every search and suggestion follows your answer. You will not be asked again, and you can change it any time under Filters.'}
        </p>
        {younger ? (
          <div className="mt-8 grid grid-cols-2 gap-3">
            {YOUNGER.map(({ label, age }) => (
              <button key={age} type="button" className="btn btn-lg" onClick={() => answer(age)}>{label}</button>
            ))}
          </div>
        ) : (
          <div className="mt-8 grid gap-3 sm:grid-cols-2">
            <button type="button" className="btn btn-primary btn-lg" onClick={() => answer(18)}>Yes, 18 or older</button>
            <button type="button" className="btn btn-lg" onClick={() => setYounger(true)}>No, I’m under 18</button>
          </div>
        )}
        <div className="mt-4">
          {younger ? (
            <button type="button" className="btn btn-ghost" onClick={() => setYounger(false)}>
              <ArrowLeft size={17} aria-hidden="true" /> Back
            </button>
          ) : (
            <button type="button" className="btn btn-ghost" onClick={() => answer(null)}>Skip and show titles up to 13+</button>
          )}
        </div>
      </div>
    </Sheet>
  );
}
