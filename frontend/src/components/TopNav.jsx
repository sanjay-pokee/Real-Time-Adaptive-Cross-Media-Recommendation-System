import { ChevronDown, House, Library, Search, Settings, SlidersHorizontal } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import AccountDialog from './AccountDialog';
import Avatar from './Avatar';
import LiquidGlass from './LiquidGlass';
import Wordmark from './Wordmark';

const MAIN = [
  { type: null, label: 'Home' },
  { type: 'movie', label: 'Films' },
  { type: 'show', label: 'Shows' },
  { type: 'book', label: 'Books' },
  { type: 'music', label: 'Music' },
];
const MORE = [
  { type: 'health', label: 'Health', hint: 'Vitamins, care and recovery' },
  { type: 'industrial', label: 'Industrial', hint: 'Tools, labs and safety' },
  { type: 'finance', label: 'Finance', hint: 'Money, tax and investing' },
  { type: 'library', label: 'My library', hint: 'Liked, saved and watch later', page: { kind: 'library' }, icon: Library },
  { type: 'settings', label: 'Settings', hint: 'Theme, age and account', page: { kind: 'settings' }, icon: Settings },
];

/** The section a page belongs to: null for the front page, undefined for none, as with a language's own page. */
function sectionOf(page) {
  if (page.kind === 'library' || page.kind === 'settings') return page.kind;
  return page.kind !== 'browse' || (page.language && !page.type) ? undefined : page.type;
}

export default function TopNav({ page, user, activeUser, filters, onNavigate, onSearch, onFilters, onAccountDeleted }) {
  const current = sectionOf(page);

  return (
    <header className="top-bar pointer-events-none fixed inset-x-0 top-0 z-40">
      <div className="nav-scrim absolute inset-x-0 top-0 h-28" aria-hidden="true" />
      <div className="gutter pointer-events-auto relative grid h-[var(--nav-h)] grid-cols-[1fr_auto] items-center gap-4 lg:grid-cols-[1fr_auto_1fr]">
        <button type="button" onClick={() => onNavigate(null)} aria-label="Nexus, go to the front page" className="justify-self-start">
          <Wordmark />
        </button>

        <MainMenu current={current} onNavigate={onNavigate} className="hidden lg:flex" />

        <div className="flex items-center gap-1 justify-self-end">
          <button type="button" className="btn btn-ghost btn-icon !text-ink" onClick={onSearch} aria-label="Search">
            <Search size={21} aria-hidden="true" />
          </button>
          <button type="button" className="btn btn-ghost min-w-[44px] !px-3 !text-ink" onClick={() => onNavigate({ kind: 'library' })} aria-label="My library" aria-current={current === 'library' ? 'page' : undefined} title="My library: liked, saved and watch later">
            <Library size={20} aria-hidden="true" />
            <span className="hidden min-[1400px]:inline" aria-hidden="true">My library</span>
          </button>
          <button type="button" className="btn btn-ghost relative min-w-[44px] !px-3 !text-ink" onClick={onFilters} aria-label={`Filters and age${filters ? `, ${filters} on` : ''}`}>
            <SlidersHorizontal size={20} aria-hidden="true" />
            {filters > 0 && <span className="num absolute right-0.5 top-0.5 flex h-[18px] min-w-[18px] items-center justify-center rounded-full bg-ink px-1 text-[0.6875rem] font-bold text-bg">{filters}</span>}
          </button>
          <button type="button" className="btn btn-ghost btn-icon hidden !text-ink sm:inline-flex" onClick={() => onNavigate({ kind: 'settings' })} aria-label="Settings" aria-current={current === 'settings' ? 'page' : undefined} title="Settings">
            <Settings size={20} aria-hidden="true" />
          </button>
          {user?.authType === 'account' ? (
            <AccountDialog user={user} onDeleted={onAccountDeleted} className="rounded-full" label={`Your account, ${activeUser.label}`}><Avatar user={activeUser} /></AccountDialog>
          ) : (
            <button type="button" className="rounded-full" onClick={() => onNavigate({ kind: 'settings' })} aria-label={`Settings, recommending as ${activeUser.label}`}><Avatar user={activeUser} /></button>
          )}
        </div>
      </div>
    </header>
  );
}

/** The sections in one glass bar. The light behind the current one flows to the next. `current` is undefined on a title page. */
export function MainMenu({ current, onNavigate, className = '' }) {
  return (
    <LiquidGlass as="nav" aria-label="Main" radius={27} className={`menu-bar h-[54px] items-center px-1.5 ${className}`}>
      {MAIN.map(({ type, label }) => <NavLink key={label} label={label} active={current === type} onClick={() => onNavigate(type)} />)}
      <MoreMenu current={current} onNavigate={onNavigate} />
    </LiquidGlass>
  );
}

/** Phones: the sections as a row along the bottom, where a thumb reaches them. */
export function BottomNav({ page, onNavigate }) {
  const current = sectionOf(page);
  return (
    <div className="fixed inset-x-0 bottom-0 z-40 flex justify-center px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] lg:hidden">
      <LiquidGlass as="nav" aria-label="Main" radius={27} className="menu-bar flex h-[54px] w-full max-w-[34rem] items-center px-1.5" style={{ '--glass-ink': 0.62 }}>
        {MAIN.map(({ type, label }) => <NavLink key={label} label={label} active={current === type} onClick={() => onNavigate(type)} compact />)}
        <MoreMenu current={current} onNavigate={onNavigate} upwards />
      </LiquidGlass>
    </div>
  );
}

function NavLink({ label, active, onClick, compact }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? 'page' : undefined}
      className={`menu-link flex h-[42px] items-center justify-center gap-2 ${compact ? 'min-w-0 flex-1 px-1 text-[min(0.8125rem,3.5vw)]' : 'px-5 text-[0.9375rem]'}`}
    >
      {label === 'Home' && !compact && <House size={17} strokeWidth={2.4} aria-hidden="true" />}
      {label}
    </button>
  );
}

function MoreMenu({ current, onNavigate, upwards = false }) {
  const [open, setOpen] = useState(false);
  const root = useRef(null);
  const id = useId();
  // On a wide screen the library and the settings have their own buttons beside this menu, lit when open.
  const here = MORE.find(({ type, page }) => type === current && (upwards || !page));

  useEffect(() => {
    if (!open) return undefined;
    const outside = (event) => { if (!root.current?.contains(event.target)) setOpen(false); };
    const key = (event) => {
      if (event.key !== 'Escape') return;
      setOpen(false);
      root.current?.querySelector('button')?.focus();
    };
    document.addEventListener('pointerdown', outside);
    document.addEventListener('focusin', outside);
    document.addEventListener('keydown', key);
    return () => {
      document.removeEventListener('pointerdown', outside);
      document.removeEventListener('focusin', outside);
      document.removeEventListener('keydown', key);
    };
  }, [open]);

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-controls={id}
        aria-current={here ? 'page' : undefined}
        className={`menu-link flex h-[42px] items-center gap-1 ${upwards ? 'px-2.5 text-[min(0.8125rem,3.5vw)]' : 'px-4 text-[0.9375rem]'}`}
      >
        {here ? here.label : 'More'}
        <ChevronDown size={16} aria-hidden="true" className={`transition-transform duration-200 ${open !== upwards ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <ul id={id} className={`menu-drop absolute right-0 m-0 w-64 list-none rounded-[22px] bg-surface-2 p-2 shadow-[0_30px_80px_-10px_var(--drop),inset_0_0_0_1px_var(--line)] ${upwards ? 'bottom-[calc(100%+14px)] origin-bottom-right' : 'top-[calc(100%+14px)] origin-top-right'}`}>
          {MORE.map(({ type, label, hint, page, icon: Icon }) => (
            <li key={type} className={type === 'library' ? 'mt-2 border-t pt-2' : undefined}>
              <button
                type="button"
                aria-current={current === type ? 'page' : undefined}
                onClick={() => { setOpen(false); onNavigate(page || type); }}
                className="block w-full rounded-[14px] px-4 py-2.5 text-left hover:bg-over/10"
              >
                <span className="flex items-center gap-2 font-semibold">{Icon && <Icon size={17} aria-hidden="true" />}{label}</span>
                <span className="block text-sm text-ink-muted">{hint}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
