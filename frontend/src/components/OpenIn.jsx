import { ArrowUpRight } from 'lucide-react';
import { directLinks, serviceUrl, tmdbWatchUrl } from '../utils/openLinks';

function countryName(code) {
  try {
    return new Intl.DisplayNames(['en'], { type: 'region' }).of(code) || code;
  } catch {
    return code;
  }
}

/** Where an item can be opened: streaming services for films and shows, the app itself for songs and books. */
export default function OpenIn({ item, watch }) {
  if (tmdbWatchUrl(item)) return <WhereToWatch item={item} watch={watch} />;

  const { heading, links } = directLinks(item);
  if (!links.length) return null;
  return (
    <section>
      <h2 className="display text-2xl">{heading}</h2>
      <ul className="m-0 mt-5 flex list-none flex-wrap gap-3 p-0">
        {links.map((link) => <li key={link.name}><ServiceLink href={link.url} name={link.name} title={item.title} /></li>)}
      </ul>
    </section>
  );
}

function WhereToWatch({ item, watch }) {
  const groups = watch?.groups || [];
  const tmdbUrl = watch?.link || tmdbWatchUrl(item);

  return (
    <section aria-busy={watch === null}>
      <h2 className="display text-2xl">Where to watch{watch?.country ? ` in ${countryName(watch.country)}` : ''}</h2>
      {watch === null ? (
        <div className="mt-5 flex gap-3" role="status" aria-label="Looking up where to watch">
          {[0, 1, 2].map((n) => <span key={n} className="skeleton h-14 w-40" aria-hidden="true" />)}
        </div>
      ) : groups.length ? (
        <>
          <dl className="m-0 mt-5 grid gap-5">
            {groups.map((group) => (
              <div key={group.kind} className="gap-6 sm:flex sm:items-start">
                <dt className="mb-2 w-28 flex-none text-ink-muted sm:mb-0 sm:pt-4">{group.label}</dt>
                <dd className="m-0 flex min-w-0 flex-wrap gap-3">
                  {group.providers.map((provider) => (
                    <ServiceLink key={provider.name} href={serviceUrl(provider.name, item.title) || tmdbUrl} name={provider.name} logo={provider.logo_url} title={item.title} />
                  ))}
                </dd>
              </div>
            ))}
          </dl>
          {/* JustWatch must be credited wherever its data is shown. */}
          <p className="mt-4 text-sm text-ink-faint">
            Availability by <a className="underline" href="https://www.justwatch.com" target="_blank" rel="noreferrer">JustWatch</a>, via{' '}
            <a className="underline" href={tmdbUrl} target="_blank" rel="noreferrer">TMDB</a>.
          </p>
        </>
      ) : (
        <p className="mt-4 text-ink-muted">
          {watch.failed ? 'The list of services could not be loaded. ' : null}
          {watch.country ? 'No service has this title right now. ' : null}
          <a className="font-semibold text-ink underline underline-offset-4" href={tmdbUrl} target="_blank" rel="noreferrer">Check on TMDB</a>
        </p>
      )}
    </section>
  );
}

function ServiceLink({ href, name, logo, title }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      aria-label={`Open ${title} in ${name} (new tab)`}
      className="inline-flex h-14 items-center gap-3 rounded-2xl bg-white/[0.08] pl-2.5 pr-4 font-semibold text-ink no-underline transition-colors hover:bg-white/[0.18]"
    >
      {logo && <img src={logo} alt="" width="38" height="38" className="h-[38px] w-[38px] flex-none rounded-[10px]" onError={(event) => { event.currentTarget.style.display = 'none'; }} />}
      <span className={logo ? '' : 'pl-2'}>{name}</span>
      <ArrowUpRight size={17} className="flex-none text-ink-muted" aria-hidden="true" />
    </a>
  );
}
