import { languageTag, nativeName } from '../utils/languages';
import Track from './Track';

/** A colour for each language, the same on every page. */
const hueOf = (code) => [...code].reduce((sum, letter) => sum * 31 + letter.charCodeAt(0), 7) % 360;

/** A language by the name it has for itself, with its English name and how many titles it has. */
export function LanguageTile({ language: { code, name, titles }, current = false, onLanguage }) {
  const own = nativeName(code);
  const named = own && own !== name;
  return (
    <button type="button" className="language-tile" style={{ '--hue': hueOf(code) }} aria-current={current ? 'page' : undefined} onClick={() => onLanguage(code)}>
      {named
        ? <span lang={languageTag(code)} dir="auto" className="clamp-1 text-xl font-bold leading-snug">{own}</span>
        : <span className="clamp-1 text-xl font-bold leading-snug">{name}</span>}
      <span className="num clamp-1 text-sm">
        {named && `${name} · `}{titles.toLocaleString('en-US')}<span className="sr-only"> titles</span>
      </span>
    </button>
  );
}

/** A tile for every language with a page of its own, the one with the most titles first. */
export default function LanguageRow({ languages, current, onLanguage, onAll }) {
  if (!languages.length) return null;
  return (
    <section aria-label="Languages" className="defer">
      <Track title="Languages" count={languages.length} onAll={onAll}>
        {languages.map((language) => <LanguageTile key={language.code} language={language} current={language.code === current} onLanguage={onLanguage} />)}
      </Track>
    </section>
  );
}
