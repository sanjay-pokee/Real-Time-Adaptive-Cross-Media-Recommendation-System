import { ChevronDown } from 'lucide-react';
import { USERS } from '../utils/users';

/** Whose history ranks the results. The browser's own menu, so it works by keyboard and on phones. */
export default function UserSelector({ value, onChange, users = USERS }) {
  const selected = users.find((user) => user.id === value) || users[0];
  return (
    <div className="relative">
      <span className="pointer-events-none absolute left-2.5 top-1/2 flex h-8 w-8 -translate-y-1/2 items-center justify-center rounded-full text-xs font-bold text-white" style={{ background: selected.accent }} aria-hidden="true">
        {selected.initials}
      </span>
      <select aria-label="Recommend as" value={selected.id} onChange={(event) => onChange(event.target.value)} className="field w-full cursor-pointer appearance-none pl-[3.25rem] pr-10 font-semibold [&>option]:bg-surface-2">
        {users.map((user) => <option key={user.id} value={user.id}>{user.label}</option>)}
      </select>
      <ChevronDown size={18} className="pointer-events-none absolute right-3.5 top-1/2 -translate-y-1/2 text-ink-muted" aria-hidden="true" />
    </div>
  );
}
