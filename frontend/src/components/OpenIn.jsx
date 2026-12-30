import { ArrowUpRight } from 'lucide-react';
import { directLinks, serviceUrl, tmdbWatchUrl } from '../utils/openLinks';
import { countryName, formatDate } from '../utils/text';
import BrandIcon from './BrandIcon';

/** Where an item can be opened: streaming services for films and shows, the app itself for songs and books. */
export default function OpenIn({ item, watch }) {
  if (tmdbWatchUrl(item)) return <WhereToWatch item={item} watch={watch} />;

  const { heading, links } = directLinks(item);
  if (!links.length) return null;
  return (
    <section>
      <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">{heading}</h2>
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
      <h2 className="display text-[clamp(1.35rem,2vw,1.9rem)]">Where to watch{watch?.country ? ` in ${countryName(watch.country)}` : ''}</h2>
      {watch === null ? (
        <div className="mt-5 flex gap-3" role="status" aria-label="Looking up where to watch">
          {[0, 1, 2].map((n) => <span key={n} className="skeleton h-14 w-40" aria-hidden="true" />)}
        </div>
      ) : groups.length ? (
        <>
          <dl className="m-0 mt-5 grid gap-5">
            {groups.map((group) => (
              <div key={group.kind} className="gap-6 sm:flex sm:items-start">
                <dt className="mb-2 w-28 flex-none text-ink-muted sm:mb-0 sm:pt-[1.15rem]">{group.label}</dt>
                <dd className="m-0 flex min-w-0 flex-wrap gap-3">
                  {group.providers.map((provider) => {
                    const direct = serviceUrl(provider.name, item.title);
                    return <ServiceLink key={provider.name} href={direct || tmdbUrl} viaTmdb={!direct} name={provider.name} logo={provider.logo_url} title={item.title} />;
                  })}
                </dd>
              </div>
            ))}
          </dl>
          {/* JustWatch must be credited wherever its data is shown. */}
          <p className="mt-4 text-sm text-ink-faint">
            Availability{watch.recorded ? ` on ${formatDate(watch.recorded)}` : ''} by <a className="underline" href="https://www.justwatch.com" target="_blank" rel="noreferrer">JustWatch</a>, via{' '}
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

/** `viaTmdb`: the service has no link into it, so this opens the title's TMDB page, which leads there. */
function ServiceLink({ href, name, logo, title, viaTmdb = false }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      aria-label={viaTmdb ? `${title} on ${name}, through its TMDB page (new tab)` : `Open ${title} in ${name} (new tab)`}
      title={viaTmdb ? `Opens ${name} through TMDB` : undefined}
      className="service"
    >
      {logo
        ? <img src={logo} alt="" width="42" height="42" className="h-[42px] w-[42px] flex-none rounded-[11px]" onError={(event) => { event.currentTarget.style.display = 'none'; }} />
        : <BrandIcon name={name} size={42} />}
      <span>{name}</span>
      <ArrowUpRight size={17} className="flex-none text-ink-muted" aria-hidden="true" />
    </a>
  );
}
