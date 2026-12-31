const ENTITIES = { amp: '&', quot: '"', apos: "'", lt: '<', gt: '>', nbsp: ' ' };

/** A description without the markup some sources leave in it: **bold**, [1] notes, tags and rulers. */
export function plainText(text) {
  return String(text || '')
    .replace(/<br\s*\/?>|<\/p>/gi, '\n')
    .replace(/<\/?[a-z][^<>]*>/gi, '')
    .replace(/&(amp|quot|apos|lt|gt|nbsp);/g, (_match, name) => ENTITIES[name])
    .replace(/&#(\d+);/g, (_match, code) => String.fromCodePoint(Number(code)))
    .replace(/\(?\[([^\]]+)\]\((?:https?:)?[^)]*\)\)?/g, '$1')
    .replace(/\s*\(\[?source[^)]*\)?\s*$/i, '')
    .replace(/\[\d+\]:?/g, '')
    .replace(/\*{2,3}|_{2,}|-{4,}|(?<=^|\s)\*(?=\w)|(?<=\w)\*(?=\W|$)/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/** In small letters without accents, so "pokemon" finds "Pokémon". */
export function plainLetters(text) {
  return String(text || '').trim().toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
}

/** "2008-01-20" as "20 January 2008"; a bare year or free text stays as it is. */
export function formatDate(value) {
  const text = String(value || '');
  if (!/^\d{4}-\d{2}-\d{2}$/.test(text)) return text.slice(0, 40);
  return new Date(`${text}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
}

/** "3 July 1962 (age 64)", or both dates for someone who has died. */
export function lifeSpan({ born, died }) {
  const exact = /^\d{4}-\d{2}-\d{2}$/;
  let age = '';
  if (exact.test(born) && (!died || exact.test(died))) {
    const end = died || new Date().toISOString().slice(0, 10);
    const years = Number(end.slice(0, 4)) - Number(born.slice(0, 4)) - (end.slice(5) < born.slice(5) ? 1 : 0);
    age = died ? ` (aged ${years})` : ` (age ${years})`;
  }
  if (!born) return died ? `Died ${formatDate(died)}` : '';
  return `${formatDate(born)}${died ? ` – ${formatDate(died)}` : ''}${age}`;
}

export function countryName(code) {
  try {
    return new Intl.DisplayNames(['en'], { type: 'region' }).of(code) || code;
  } catch {
    return code;
  }
}

/** 129 minutes as "2h 9m". */
export function runningTime(minutes) {
  return [minutes >= 60 && `${Math.floor(minutes / 60)}h`, minutes % 60 > 0 && `${minutes % 60}m`].filter(Boolean).join(' ');
}
