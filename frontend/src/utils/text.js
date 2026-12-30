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
