/**
 * Links that open an item in the service that has it.
 *
 * TMDB names the services showing a film but gives no link into each one, so a
 * button opens that service's own search for the title. Only services whose
 * search link was checked to work are listed; the rest open the title's TMDB
 * page, which links onward. On a phone these addresses open the installed app.
 */

const q = encodeURIComponent;

const SERVICE_SEARCH = [
  [/^netflix/i, (title) => `https://www.netflix.com/search?q=${q(title)}`],
  // MX Player's own site now forwards to Prime Video, which carries its titles.
  [/^amazon (prime )?video$| amazon channel$|^(amazon )?mx player$/i, (title) => `https://www.primevideo.com/search?phrase=${q(title)}`],
  [/^jiohotstar/i, (title) => `https://www.hotstar.com/in/explore?search_query=${q(title)}`],
  [/^apple tv( store)?$| apple tv channel$/i, (title) => `https://tv.apple.com/in/search?term=${q(title)}`],
  // The title alone: adding "full movie" brings up pirated uploads before the official rental.
  [/^youtube/i, (title) => `https://www.youtube.com/results?search_query=${q(title)}`],
  [/^crunchyroll$/i, (title) => `https://www.crunchyroll.com/search?q=${q(title)}`],
  [/^mubi$/i, (title) => `https://mubi.com/en/search/films?query=${q(title)}`],
];

/** That service's search for a title, or '' when there is no link known to work. */
export function serviceUrl(service, title) {
  const match = SERVICE_SEARCH.find(([name]) => name.test(service));
  return match ? match[1](title) : '';
}

/** The TMDB "where to watch" page of a film or show, or '' for anything else. */
export function tmdbWatchUrl(item) {
  const match = /^(movie:tmdb_api|show:tmdb_tv_api):(\d+)$/.exec(item?.global_id || '');
  if (!match) return '';
  return `https://www.themoviedb.org/${match[1].startsWith('movie') ? 'movie' : 'tv'}/${match[2]}/watch?locale=IN`;
}

/** Where a song or book opens. Products have none: old Amazon listings are often gone. */
export function directLinks(item) {
  const [type, source, id = ''] = String(item?.global_id || '').split(':');

  if (type === 'music') {
    const search = q([item.title, String(item.creators || '').split(',')[0].trim()].filter(Boolean).join(' '));
    const isTrack = source === 'spotify_songs' && /^[A-Za-z0-9]{22}$/.test(id);
    return {
      heading: 'Listen',
      links: [
        { name: 'Spotify', url: isTrack ? `https://open.spotify.com/track/${id}` : `https://open.spotify.com/search/${search}` },
        { name: 'YouTube Music', url: `https://music.youtube.com/search?q=${search}` },
      ],
    };
  }
  if (source === 'openlibrary_api' && /^OL\d+W$/.test(id)) {
    return { heading: 'Read', links: [{ name: 'Open Library', url: `https://openlibrary.org/works/${id}` }] };
  }
  return { heading: '', links: [] };
}

/** The one place to send someone who just wants to press play, or null. */
export function bestLink(item, watch) {
  const direct = directLinks(item);
  if (direct.links.length) return { name: direct.links[0].name, url: direct.links[0].url, verb: direct.heading };
  for (const group of watch?.groups || []) {
    if (group.kind === 'rent_buy') continue;
    for (const provider of group.providers) {
      const url = serviceUrl(provider.name, item.title);
      if (url) return { name: provider.name, url, verb: 'Watch', logo: provider.logo_url };
    }
  }
  return null;
}
