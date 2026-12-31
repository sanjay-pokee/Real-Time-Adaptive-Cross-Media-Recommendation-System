import { Search } from 'lucide-react';

/** A box that narrows the list below it while typing. */
export default function FilterBox({ label, value, onChange }) {
  return (
    <label className="relative block w-full sm:w-[22rem]">
      <span className="sr-only">{label}</span>
      <Search size={18} className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-ink-faint" aria-hidden="true" />
      <input
        type="search"
        className="field w-full pl-11 pr-4"
        placeholder={label}
        value={value}
        autoComplete="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  );
}
