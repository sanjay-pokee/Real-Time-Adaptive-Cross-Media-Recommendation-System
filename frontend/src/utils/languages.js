// The catalogue's codes are ISO 639-1 as TMDB gives them. These a browser knows under another tag.
const TAGS = { cn: 'yue', sh: 'sr-Latn', mo: 'ro', nb: 'no' };
const NAMES = { cn: 'Cantonese', sh: 'Serbo-Croatian', nan: 'Taiwanese', tl: 'Filipino' };

/** The value for a `lang` attribute, so that a font and a screen reader fit the text. */
export const languageTag = (code) => TAGS[code] || code;

/** "Tamil" for "ta", or "" for none. */
export function languageName(code) {
  if (!code || code === 'xx') return '';
  try {
    return NAMES[code] || new Intl.DisplayNames(['en'], { type: 'language', fallback: 'none' }).of(code) || '';
  } catch {
    return '';
  }
}

/** What its speakers call it, "தமிழ்" for "ta", or "" where the browser does not know. */
export function nativeName(code) {
  const tag = languageTag(code);
  try {
    // Asked in a language it lacks, the browser would answer in its own.
    if (!Intl.DisplayNames.supportedLocalesOf([tag]).length) return '';
    const name = new Intl.DisplayNames([tag], { type: 'language', fallback: 'none' }).of(tag) || '';
    return name.charAt(0).toLocaleUpperCase(tag) + name.slice(1);
  } catch {
    return '';
  }
}
