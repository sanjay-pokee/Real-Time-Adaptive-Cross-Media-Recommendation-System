import { imageFor } from './cover';

/**
 * Every size a picture's host can serve, so the browser can pick the sharpest
 * one the screen shows. `sources` is [url, width] from smallest to largest.
 */
const TMDB = /(image\.tmdb\.org\/t\/p\/)(?:[wh]\d+|original)(\/)/;
const APPLE = /(mzstatic\.com\/image\/thumb\/.+\/)\d+x\d+(bb\.\w+)$/;
const LASTFM = /(lastfm[^/]*\.fastly\.net\/i\/u\/)[^/]+(\/)/;
const ARCHIVE = /(coverartarchive\.org\/release-group\/[^/]+\/front-)\d+$/;
const AMAZON = /(m\.media-amazon\.com\/images\/I\/[^.]+)\.[^/]*?(\.\w+)$/;

function tmdb(url, sizes) {
  return sizes.map(([size, width]) => [url.replace(TMDB, `$1${size}$2`), width]);
}

function posterSources(url) {
  if (TMDB.test(url)) return tmdb(url, [['w342', 342], ['w500', 500], ['w780', 780], ['w1280', 1280]]);
  if (APPLE.test(url)) return [300, 600, 1000].map((size) => [url.replace(APPLE, `$1${size}x${size}$2`), size]);
  if (LASTFM.test(url)) return [[url, 300], [url.replace(LASTFM, '$1770x0$2'), 770]];
  if (ARCHIVE.test(url)) return [250, 500, 1200].map((size) => [url.replace(ARCHIVE, `$1${size}`), size]);
  // Without its size suffix Amazon returns the photo as it was uploaded.
  if (AMAZON.test(url)) return [[url, 400], [url.replace(AMAZON, '$1$2'), 1000]];
  return [[url, 330]];
}

function backdropSources(url) {
  if (!TMDB.test(url)) return [[url, 1280]];
  return tmdb(url, [['w780', 780], ['w1280', 1280], ['w1920', 1920], ['original', 3840]]);
}

const toSet = (sources) => (sources.length > 1 ? sources.map(([url, width]) => `${url} ${width}w`).join(', ') : undefined);

/** { src, srcSet, preview } for a title's cover, or null when it has none. */
export function posterArt(item) {
  const url = imageFor(item);
  if (!url) return null;
  const sources = posterSources(url);
  return {
    src: sources[Math.min(1, sources.length - 1)][0],
    srcSet: toSet(sources),
    preview: TMDB.test(url) ? url.replace(TMDB, '$1w92$2') : sources[0][0],
  };
}

/** The same for its wide photograph. Only films and shows have one. */
export function backdropArt(item) {
  const url = String(item?.backdrop_url || '').trim();
  if (!url) return null;
  const sources = backdropSources(url);
  return {
    src: sources[Math.min(1, sources.length - 1)][0],
    srcSet: toSet(sources),
    preview: TMDB.test(url) ? url.replace(TMDB, '$1w300$2') : url,
  };
}

/** The wide photograph just large enough to fill this many CSS pixels sharply. */
export function backdropUrlFor(item, cssWidth) {
  const url = String(item?.backdrop_url || '').trim();
  if (!url) return '';
  const needed = cssWidth * Math.min(window.devicePixelRatio || 1, 2);
  const sources = backdropSources(url);
  // A picture up to a tenth short of the screen looks the same and loads in half the time.
  return (sources.find(([, width]) => width >= needed * 0.9) || sources[sources.length - 1])[0];
}

/**
 * The address to load a picture from when its pixels will be read (the hero's drop, the
 * page's colour). Some hosts leave out the permission header on ordinary
 * requests, and a browser that has cached such a copy refuses it here, so these
 * requests are kept apart from the ordinary ones.
 */
export function readableUrl(url) {
  return `${url}${url.includes('?') ? '&' : '?'}cors=1`;
}

/** { src, srcSet } for someone's photograph, for the size it is shown at. */
export function photoArt(url) {
  if (!TMDB.test(url)) return { src: url };
  const [small, large] = ['w185', 'h632'].map((size) => url.replace(TMDB, `$1${size}$2`));
  return { src: small, srcSet: `${small} 185w, ${large} 421w` };
}

/** A small copy for reading colours from. */
export function tinyArtUrl(item) {
  return backdropArt(item)?.preview || posterArt(item)?.preview || '';
}

/** Product photographs sit on white and are shown whole; covers fill their frame. */
export function isProductPhoto(item) {
  return /m\.media-amazon\.com/.test(String(item?.image_url || ''));
}

/** Records and product photos are square; posters and books are tall. */
export function artShape(contentType) {
  return ['music', 'health', 'industrial'].includes(contentType) ? 'square' : 'tall';
}
