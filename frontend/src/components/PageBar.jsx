import { ArrowLeft, House, Search } from 'lucide-react';
import { GlassButton } from './LiquidGlass';
import { MainMenu } from './TopNav';

/** The bar over a title, person or studio: back one step, or anywhere in one. `name` shows once its heading has scrolled away; until then a film's bar lies `overArt`. */
export default function PageBar({ name, overArt, onBack, onNavigate, onSearch }) {
  return (
    <div className="page-bar pointer-events-none sticky top-0 z-30 h-0" data-over-art={overArt || undefined}>
      <div className={`absolute inset-x-0 top-0 h-28 bg-gradient-to-b from-bg from-60% to-transparent transition-opacity duration-300 ${name ? '' : 'opacity-0'}`} aria-hidden="true" />
      <div className="gutter relative grid h-[var(--nav-h)] grid-cols-[1fr_auto] items-center gap-4 *:pointer-events-auto lg:grid-cols-[1fr_auto_1fr]">
        <div className="flex min-w-0 items-center gap-2.5">
          <GlassButton onClick={onBack} className="pl-4 pr-5"><ArrowLeft size={20} aria-hidden="true" /> Back</GlassButton>
          <GlassButton onClick={() => onNavigate(null)} className="px-4 lg:hidden"><House size={19} aria-hidden="true" /> Home</GlassButton>
          {name && <span className="fade-in hidden truncate pl-2 font-semibold sm:block" aria-hidden="true">{name}</span>}
        </div>
        <MainMenu onNavigate={onNavigate} className="hidden lg:flex" />
        <GlassButton onClick={onSearch} aria-label="Search" className="w-[50px] justify-self-end"><Search size={20} aria-hidden="true" /></GlassButton>
      </div>
    </div>
  );
}
