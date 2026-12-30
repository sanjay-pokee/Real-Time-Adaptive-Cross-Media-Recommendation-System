import { ArrowUpRight, RefreshCw, ShieldAlert } from 'lucide-react';
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { checkHealth, getDomains } from '../api/client';
import AdvisoryBanner from '../components/AdvisoryBanner';
import AgeDialog from '../components/AgeDialog';
import ContentFilter from '../components/ContentFilter';
import FiltersSheet from '../components/FiltersSheet';
import Hero, { HeroSkeleton } from '../components/Hero';
import { PeopleRow } from '../components/People';
import { LeadResult, ResultCard, ResultsSkeleton } from '../components/ResultCard';
import Row, { RowSkeleton } from '../components/Row';
import SearchBar from '../components/SearchBar';
import Sheet from '../components/Sheet';
import StudioRow from '../components/StudioRow';
import TitlePage from '../components/TitlePage';
import Toast from '../components/Toast';
import TopNav, { BottomNav } from '../components/TopNav';
import { contentTypeLabel } from '../utils/contentTypes';
import { tinyArtUrl } from '../utils/images';
import { tintPage } from '../utils/palette';
import { createToast } from '../utils/toast';
import { useBrowse } from '../utils/useBrowse';
import { usePlace } from '../utils/usePlace';
import { useSearch } from '../utils/useSearch';
import { usePerson } from '../utils/useWatch';
import { USERS } from '../utils/users';
import { addRecent, readAudience, readFollowed, readRecent, removeRecent, saveAudience, toggleFollowed, viewerKey } from '../utils/viewer';

const TEEN_CEILING = 13;
const SAFE_AGE = 7;
const NOT_ASKED = { age: null, safeMode: false };

// Things to ask that show what searching by meaning can do.
const EXAMPLES = [
  'man relives the same day over and over',
  'old man flies his house with balloons',
  'movies like inception',
  'space adventure with aliens',
  'gangster in england with brothers who wears caps',
  'how to invest my money',
  'Christopher Nolan',
];

const NO_TYPES = [];

export default function Home({ authenticatedUser, onLogout, onAccountDeleted }) {
  const viewer = viewerKey(authenticatedUser);
  const users = useMemo(
    () => (USERS.some((user) => user.id === authenticatedUser.id) ? USERS : [authenticatedUser, ...USERS]),
    [authenticatedUser],
  );

  // null until this person has been asked their age, which happens once.
  const [answered, setAnswered] = useState(() => readAudience(viewer));
  const audience = answered || NOT_ASKED;
  const [askAgain, setAskAgain] = useState(false);
  const asking = !answered || askAgain;

  const [userId, setUserId] = useState(authenticatedUser.id);
  const [domain, setDomain] = useState(null);
  const [topK, setTopK] = useState(10);
  const [catalog, setCatalog] = useState({ domains: [], content_types: [] });
  const [status, setStatus] = useState('checking');
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [recent, setRecent] = useState(() => readRecent(viewer));
  const [followed, setFollowed] = useState(() => readFollowed(viewer));
  const [toasts, setToasts] = useState([]);
  const pageSearch = useRef(null);

  const { page, titles, openPage, updatePage, openTitle, openPerson, openStudio, back } = usePlace();
  const title = titles.at(-1) || null;
  const activeUser = users.find((user) => user.id === userId) || users[0];

  const onAudience = useCallback((next) => {
    setAnswered(next);
    saveAudience(viewer, next);
  }, [viewer]);

  const addToast = useCallback(({ message, type, title: heading, duration }) => {
    setToasts((current) => [...current.slice(-2), createToast(message, type, heading, duration)]);
  }, []);
  const dismissToast = useCallback((id) => setToasts((current) => current.filter((toast) => toast.id !== id)), []);

  const onFollow = useCallback((person) => {
    const next = toggleFollowed(viewer, person);
    setFollowed(next);
    if (next[0]?.ref === person.ref) addToast({ type: 'success', message: `Following ${person.name}. Their titles are on your home page.` });
  }, [viewer, addToast]);

  const connect = useCallback(async () => {
    setStatus('checking');
    try {
      await checkHealth();
      setStatus('online');
      setCatalog(await getDomains());
    } catch {
      setStatus((current) => (current === 'online' ? current : 'offline'));
    }
  }, []);
  useEffect(() => { connect(); }, [connect]);

  const browse = useBrowse({
    type: page.kind === 'browse' ? page.type : null,
    age: audience.age,
    safeMode: audience.safeMode,
    userId,
    enabled: page.kind === 'browse',
  });

  const activeDomain = catalog.domains.find((entry) => entry.name === domain) || null;
  const offeredTypes = activeDomain?.content_types || catalog.content_types;
  const contentType = page.kind === 'search' && offeredTypes.includes(page.type) ? page.type : null;
  const search = useSearch(page.kind === 'search' ? {
    query: page.query,
    user_id: userId,
    top_k: topK,
    content_type: contentType,
    domain,
    age: audience.age,
    safe_mode: audience.safeMode,
    spellcheck: page.spellcheck ?? true,
  } : null);

  const runSearch = useCallback((query, options = {}) => {
    setSearchOpen(false);
    setRecent(addRecent(viewer, query));
    openPage({ kind: 'search', query, type: null, ...options });
  }, [openPage, viewer]);

  const navigate = useCallback((type) => openPage({ kind: 'browse', type }), [openPage]);
  const openSimilar = useCallback((item) => openTitle(item, { focus: 'similar' }), [openTitle]);

  // "/" and the menu's search button use the box on the page while it is in view.
  const startSearch = useCallback(() => {
    const box = pageSearch.current?.getBoundingClientRect();
    if (box && box.top > 0 && box.bottom < window.innerHeight) pageSearch.current.querySelector('input').focus();
    else setSearchOpen(true);
  }, []);
  useEffect(() => {
    function onKey(event) {
      if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.target.closest('input, textarea, select, dialog[open]')) return;
      event.preventDefault();
      startSearch();
    }
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [startSearch]);

  useEffect(() => {
    const place = title?.title || (page.kind === 'search' ? page.query : page.type && contentTypeLabel(page.type));
    document.title = place ? `${place} | Nexus` : 'Nexus';
  }, [title, page]);

  const effectiveAge = audience.safeMode ? SAFE_AGE : audience.age ?? TEEN_CEILING;
  const titleDomain = catalog.domains.find((entry) => entry.content_types?.includes(title?.content_type));

  const searchBox = {
    onSearch: runSearch,
    onSetAge: () => { setSearchOpen(false); setAskAgain(true); },
    audience: { ...audience, domain },
    recent,
    onForget: (query) => setRecent(removeRecent(viewer, query)),
  };
  const offline = status === 'offline';
  const covered = Boolean(title) || asking;

  return (
    <div className="relative min-h-screen pb-28 lg:pb-16">
      <div className="ambience" aria-hidden="true" />
      <TopNav
        page={page}
        user={authenticatedUser}
        activeUser={activeUser}
        filters={[domain, audience.safeMode].filter(Boolean).length}
        onNavigate={navigate}
        onSearch={startSearch}
        onFilters={() => setFiltersOpen(true)}
        onLogout={onLogout}
        onAccountDeleted={onAccountDeleted}
      />
      <BottomNav page={page} onNavigate={navigate} />

      <main>
        {page.kind === 'browse' ? (
          <BrowsePage
            key={String(page.type)}
            {...{ browse, page, searchBox, pageSearch, offline, covered, audience, followed }}
            onOpen={openTitle}
            onPerson={openPerson}
            onStudio={openStudio}
            onSimilar={openSimilar}
            onSetAge={() => setAskAgain(true)}
            onRetry={() => { connect(); browse.retry(); }}
          />
        ) : (
          <SearchPage
            {...{ search, page, searchBox, pageSearch, offline, audience, effectiveAge, activeDomain, contentType, offeredTypes, userId, covered }}
            onType={(type) => updatePage({ type })}
            onExact={() => updatePage({ spellcheck: false })}
            onClearDomain={() => setDomain(null)}
            onSetAge={() => setAskAgain(true)}
            onAdult={() => onAudience({ ...audience, safeMode: false })}
            onOpen={openTitle}
            onSimilar={openSimilar}
            onToast={addToast}
            onRetry={() => { connect(); search.retry(); }}
          />
        )}
      </main>

      {title && (
        <TitlePage
          item={title}
          depth={titles.length}
          followed={followed}
          onFollow={onFollow}
          onPerson={openPerson}
          onStudio={openStudio}
          onNavigate={navigate}
          onSearch={() => setSearchOpen(true)}
          onSetAge={() => setAskAgain(true)}
          results={page.kind === 'search' ? search.results : []}
          query={page.kind === 'search' ? page.query : ''}
          userId={userId}
          audience={audience}
          effectiveAge={effectiveAge}
          similarTypes={titleDomain?.content_types || NO_TYPES}
          advisory={titleDomain?.advisory}
          onOpen={openTitle}
          onBack={back}
          onToast={addToast}
        />
      )}

      <FiltersSheet
        open={filtersOpen}
        onClose={() => setFiltersOpen(false)}
        audience={audience}
        onAudience={onAudience}
        domains={catalog.domains}
        domain={domain}
        onDomain={setDomain}
        topK={topK}
        onTopK={setTopK}
        users={users}
        userId={userId}
        onUser={setUserId}
        topResult={search.results[0] || null}
        status={status}
        onRetry={connect}
        onLogout={onLogout}
      />

      <Sheet open={searchOpen} onClose={() => setSearchOpen(false)} title="Search" header={false} className="sheet-search">
        {searchOpen && <SearchBar {...searchBox} autoFocus disabled={offline} />}
      </Sheet>

      <AgeDialog
        open={asking}
        onAnswer={(age) => {
          setAskAgain(false);
          onAudience({ ...audience, age });
        }}
      />
      <Toast toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}

function BrowsePage({ browse, page, searchBox, pageSearch, offline, covered, audience, followed, onOpen, onPerson, onStudio, onSimilar, onSetAge, onRetry }) {
  const { hero, liked, status } = browse;
  // What someone likes comes right after the charts everyone sees.
  const lead = page.type ? 1 : 2;
  const rows = [...browse.rows.slice(0, lead), ...liked, ...browse.rows.slice(lead)];
  const empty = status === 'ready' && !rows.length;
  const screen = page.type === null || page.type === 'movie' || page.type === 'show';

  return (
    <>
      {hero.length > 0
        ? <Hero key={hero[0].global_id} items={hero} onOpen={onOpen} onSimilar={onSimilar} covered={covered} />
        : status === 'loading' && !offline ? <HeroSkeleton /> : <div className="h-36" />}

      <div ref={pageSearch} className={`gutter relative z-20 mx-auto w-full max-w-[calc(56rem+2*var(--gutter))] ${hero.length || status === 'loading' ? '-mt-9' : ''}`}>
        <SearchBar {...searchBox} disabled={offline} />
      </div>
      <Examples onSearch={searchBox.onSearch} />

      {offline || status === 'error' ? (
        <Offline onRetry={onRetry} />
      ) : empty ? (
        <Message title={`${contentTypeLabel(page.type)} is for viewers aged 18 and over`}>
          <p>{audience.safeMode ? 'Family mode is on, which hides it.' : audience.age === null ? 'Tell us your age to see it.' : `Your age is set to ${audience.age}.`}</p>
          <button type="button" className="btn btn-primary mt-6" onClick={onSetAge}>Set age</button>
        </Message>
      ) : (
        <div className="mt-14 grid grid-cols-1 gap-12 lg:gap-16">
          {status === 'loading'
            ? [0, 1, 2].map((n) => <RowSkeleton key={n} />)
            : rows.map((row, index) => (
              <Fragment key={row.title}>
                <Row row={row} onOpen={onOpen} deferred={index > 1} />
                {index === lead - 1 && page.type === null && <Followed people={followed} audience={audience} onOpen={onOpen} onPerson={onPerson} />}
                {index === lead && screen && <StudioRow onStudio={onStudio} />}
              </Fragment>
            ))}
        </div>
      )}
    </>
  );
}

/** The people this viewer follows, and what the two latest are known for. */
function Followed({ people, audience, onOpen, onPerson }) {
  if (!people.length) return null;
  return (
    <>
      <PeopleRow title="People you follow" people={people} onPerson={onPerson} />
      {people.slice(0, 2).map((person) => <FollowedRow key={person.ref} person={person} audience={audience} onOpen={onOpen} />)}
    </>
  );
}

function FollowedRow({ person, audience, onOpen }) {
  const items = usePerson(person.ref, audience)?.items || [];
  return items.length > 2 ? <Row row={{ title: `From ${person.name}`, items: items.slice(0, 18) }} onOpen={onOpen} deferred /> : null;
}

function Examples({ onSearch }) {
  return (
    <div className="gutter mx-auto mt-6 flex max-w-[calc(74rem+2*var(--gutter))] gap-x-2 gap-y-2.5 overflow-x-auto [scrollbar-width:none] lg:flex-wrap lg:justify-center" role="group" aria-label="Things to try">
      {EXAMPLES.map((example) => (
        <button key={example} type="button" className="pill flex-none" onClick={() => onSearch(example)}>{example}</button>
      ))}
    </div>
  );
}

function SearchPage({
  search, page, searchBox, pageSearch, offline, audience, effectiveAge, activeDomain, contentType, offeredTypes, userId, covered,
  onType, onExact, onClearDomain, onSetAge, onAdult, onOpen, onSimilar, onToast, onRetry,
}) {
  const { status, results, refreshing, corrected, notice, advisory, elapsed, error } = search;
  const top = results[0] || null;
  const topArt = top ? tinyArtUrl(top) : '';
  useEffect(() => (covered || !topArt ? undefined : tintPage(topArt)), [topArt, covered]);

  // Regulated domains and the industrial catalogue are for adults only, so an
  // empty page there is the age check at work and not a search that failed.
  const blocked = effectiveAge < 18 && (
    (activeDomain?.risk_tier ?? 0) >= 1 || activeDomain?.name === 'industry' || ['health', 'industrial', 'finance'].includes(contentType)
  );
  const cards = { query: page.query, userId, onOpen, onSimilar, onToast };

  return (
    <div className="pt-[calc(var(--nav-h)+1.25rem)]">
      <div ref={pageSearch} className="gutter relative z-20 mx-auto w-full max-w-[calc(56rem+2*var(--gutter))]">
        <SearchBar {...searchBox} initial={page.query} loading={status === 'loading' || refreshing} disabled={offline} />
      </div>
      <ContentFilter
        value={contentType}
        onChange={onType}
        contentTypes={offeredTypes}
        className="gutter mt-5 overflow-x-auto [scrollbar-width:none] lg:justify-center"
      />

      <div className="gutter mt-10">
        {offline ? (
          <Offline onRetry={onRetry} />
        ) : status === 'loading' ? (
          <ResultsSkeleton />
        ) : status === 'error' ? (
          <Message title="That search did not finish">
            <p>
              {/timeout/i.test(String(error))
                ? 'The engine took longer than 15 seconds. The first search after it starts is the slow one, so trying again usually works.'
                : 'The engine answered with an error. Try again, and check that it is still running if it keeps happening.'}
            </p>
            <p className="mt-3 break-words font-mono text-sm text-ink-faint">{String(error)}</p>
            <button type="button" className="btn btn-primary mt-6" onClick={onRetry}><RefreshCw size={17} aria-hidden="true" /> Try again</button>
          </Message>
        ) : results.length ? (
          <>
            <div className="mb-8 grid gap-3">
              <p className="num text-ink-muted" role="status">
                {results.length} results for “{corrected || page.query}”{elapsed !== null && ` in ${(elapsed / 1000).toFixed(2)} s`}
                {/* Results for a corrected query are not results for what was typed; a rare title can look like a typo. */}
                {corrected && (
                  <>. Not what you meant? <button type="button" className="font-semibold text-ink underline underline-offset-4" onClick={onExact}>Search for “{page.query}”</button></>
                )}
              </p>
              {notice && (
                <p className="flex flex-wrap items-center gap-x-3 gap-y-2" role="status">
                  <ShieldAlert size={19} className="flex-none text-warn" aria-hidden="true" />
                  <span>{notice}</span>
                  <button type="button" className="font-semibold underline underline-offset-4" onClick={onSetAge}>Set age</button>
                </p>
              )}
              <AdvisoryBanner advisory={advisory} />
            </div>
            <div className={`transition-opacity duration-300 ${refreshing ? 'opacity-45' : ''}`}>
              <LeadResult key={top.global_id} item={top} {...cards} />
              <div className="rise mt-16 grid gap-x-6 gap-y-12 sm:grid-cols-2 xl:grid-cols-3">
                {results.slice(1).map((item, index) => <ResultCard key={item.global_id} item={item} index={index} {...cards} />)}
              </div>
            </div>
          </>
        ) : blocked ? (
          <Message title="This section is for viewers aged 18 and over">
            <p>{audience.safeMode ? 'Family mode is on, which hides it.' : audience.age === null ? 'Tell us your age to search it.' : `Your age is set to ${audience.age}.`}</p>
            {audience.safeMode
              ? <button type="button" className="btn btn-primary mt-6" onClick={onAdult}>Turn off family mode</button>
              : <button type="button" className="btn btn-primary mt-6" onClick={onSetAge}>Set age</button>}
          </Message>
        ) : (
          <Message title={`Nothing found for “${page.query}”`}>
            <p>{contentType || activeDomain ? 'There may be matches outside this section.' : 'Check the spelling, or describe what you want in a few words.'}</p>
            {notice && <p className="mt-3">{notice}</p>}
            {(contentType || activeDomain) && (
              <button type="button" className="btn btn-primary mt-6" onClick={() => { onClearDomain(); onType(null); }}>Search everything</button>
            )}
          </Message>
        )}
      </div>
    </div>
  );
}

function Message({ title, children }) {
  return (
    <div className="gutter mx-auto max-w-2xl py-24 text-center text-ink-muted" role="status">
      <h1 className="display mb-4 text-[clamp(1.6rem,3vw,2.4rem)] text-ink">{title}</h1>
      {children}
    </div>
  );
}

function Offline({ onRetry }) {
  return (
    <Message title="The engine is not running">
      <p>Start it with this command. It needs about 40 seconds to load.</p>
      <code className="panel-flat mt-5 block select-all break-words px-3 py-3 font-mono text-[13px] text-ink">
        .venv\Scripts\python.exe -m uvicorn backend.app:app --port 8000
      </code>
      <button type="button" className="btn btn-primary mt-6" onClick={onRetry}><RefreshCw size={17} aria-hidden="true" /> Try again</button>
      <p className="mt-6 text-sm">
        <a className="underline underline-offset-4" href="/api/health" target="_blank" rel="noreferrer">Check its status <ArrowUpRight size={14} className="inline" aria-hidden="true" /></a>
      </p>
    </Message>
  );
}
