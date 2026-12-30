import { BookOpen } from 'lucide-react';
import { BRAND_ICONS } from '../utils/brandIcons';

/** A service's own mark. `tile` sets it on its colour like an app icon; without it, it takes the text's colour. */
export default function BrandIcon({ name, size = 38, tile = true }) {
  const brand = BRAND_ICONS[name];
  if (!brand) {
    return name === 'Open Library' ? (
      <span className="flex flex-none items-center justify-center rounded-[26%] bg-[#e2dcc5] text-[#3a5a78]" style={{ width: size, height: size }} aria-hidden="true">
        <BookOpen size={size * 0.56} strokeWidth={2.2} />
      </span>
    ) : null;
  }
  if (!tile) return <svg viewBox="0 0 24 24" width={size} height={size} fill="currentColor" aria-hidden="true"><path d={brand.path} /></svg>;
  return (
    <svg viewBox="0 0 38 38" width={size} height={size} className="flex-none" aria-hidden="true">
      <rect width="38" height="38" rx="10" fill={brand.ground} />
      <path d={brand.path} fill={brand.ink} transform="translate(8 8) scale(0.9167)" />
    </svg>
  );
}
