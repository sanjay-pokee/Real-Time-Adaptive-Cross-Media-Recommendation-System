import { decomposeScore } from './scoring';

const ART_TYPES = new Set(['movie', 'show', 'book', 'music']);

/** One short line on why a result is here, in the viewer's words rather than the engine's. */
export function shortReason(item, query) {
  if (item.match_kind === 'title') return 'The title you searched for';
  const points = new Map(decomposeScore(item).parts.map((part) => [part.key, part.points]));
  // Says more than "Genre: Thriller", which everything else on the page shares.
  if (item.purchase_with && (points.get('purchase') || 0) > 0.15) return `Often bought by people who bought “${item.purchase_with}”`;
  if (item.kg_explanation) {
    const reason = item.kg_explanation.replace(/ \(matches your search\)$/, '');
    // A supplement or a drill has a category, not a genre.
    return ART_TYPES.has(item.content_type) ? reason : reason.replace(/^Genre:/, 'Category:');
  }
  if (item.match_kind === 'creator') return `Made by, or starring, “${query}”`;
  if (item.match_kind === 'keyword') return `Filed under “${query}”`;

  if ((points.get('ema') || 0) > 0.05) return 'Close to what you asked for, and to what you have been picking lately';
  if ((points.get('profile') || 0) > 0.05) return 'Close to what you asked for, and to your taste';
  if ((points.get('graph') || 0) > 0.05) return 'Close to what you asked for, and liked by people with your taste';
  return 'Close in meaning to what you asked for';
}

const YEAR = /^\d{4}/;

/** "2010", "8.4", "Christopher Nolan": the facts that exist, in reading order. */
export function factsOf(item) {
  const rating = item.rating === '' || item.rating == null ? null : Number(item.rating);
  return {
    year: YEAR.exec(String(item.release_date || ''))?.[0] || '',
    rating: Number.isFinite(rating) && rating > 0 ? rating : null,
    creators: String(item.creators || '').split(',').map((name) => name.trim()).filter(Boolean),
  };
}
