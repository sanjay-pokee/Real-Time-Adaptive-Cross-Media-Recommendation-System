import { useState } from 'react';
import { nativeName } from '../utils/languages';
import { plainLetters } from '../utils/text';
import ContentFilter from './ContentFilter';
import FilterBox from './FilterBox';
import { LanguageTile } from './LanguageRow';
import PageHeading from './PageHeading';

const KINDS = ['movie', 'show', 'book', 'music'];
const SORTS = {
  titles: { label: 'Most titles' },
  name: { label: 'A to Z', by: (a, b) => a.name.localeCompare(b.name) },
};

/** Every language with a page of its own, of all titles or of one kind. */
export default function LanguagesPage({ languages, status, type, onType, onLanguage, children }) {
  const [typed, setTyped] = useState('');
  const [sort, setSort] = useState('titles');
  const wanted = plainLetters(typed);
  const shown = languages.filter(({ code, name }) => (
    [name, nativeName(code), code].some((text) => plainLetters(text).includes(wanted))
  ));
  if (SORTS[sort].by) shown.sort(SORTS[sort].by);

  return (
    <>
      <PageHeading title="Languages" note="Pick one to see its best known films, shows, books and songs.">
        <FilterBox label="Find a language" value={typed} onChange={setTyped} />
      </PageHeading>
      <div className="gutter mt-8 flex flex-wrap items-center justify-between gap-4">
        <ContentFilter value={type} onChange={onType} contentTypes={KINDS} label="Kind of title" className="side-scroll" />
        <label className="flex items-center gap-3 text-ink-muted">
          Sort by
          <select className="pill sort-select" value={sort} onChange={(event) => setSort(event.target.value)}>
            {Object.entries(SORTS).map(([key, { label }]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </label>
      </div>
      <div className="gutter mt-7">
        {children || (status === 'loading' ? (
          <div className="tile-grid" role="status" aria-label="Loading languages">
            {Array.from({ length: 18 }, (_, index) => <div key={index} className="skeleton h-[clamp(92px,8.4vw,128px)]" />)}
          </div>
        ) : (
          <>
            <p className="mb-5 text-ink-muted" role="status">
              {shown.length ? `${shown.length} ${shown.length === 1 ? 'language' : 'languages'}` : `No language here matches “${typed}”.`}
            </p>
            <ul className="tile-grid m-0 list-none p-0">
              {shown.map((language) => <li key={language.code}><LanguageTile language={language} onLanguage={onLanguage} /></li>)}
            </ul>
          </>
        ))}
      </div>
    </>
  );
}
