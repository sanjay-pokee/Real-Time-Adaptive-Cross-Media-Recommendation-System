import { readableUrl } from './images';
import { getSettings } from './settings';

/**
 * The colour a picture is remembered by: deep enough to read on the light
 * ground, bright enough on the dark one. The page takes its only colour from it.
 */
const cache = new Map();
const SIZE = 28;

function toOklab(r, g, b) {
  const linear = [r, g, b].map((channel) => {
    const value = channel / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  const [lr, lg, lb] = linear;
  const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
  const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
  const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function dominantHue(pixels) {
  // Pixels vote for a hue, the more strongly the more colourful they are.
  const votes = Array.from({ length: 24 }, () => ({ weight: 0, a: 0, b: 0 }));
  for (let index = 0; index < pixels.length; index += 4) {
    const [lightness, a, b] = toOklab(pixels[index], pixels[index + 1], pixels[index + 2]);
    const chroma = Math.hypot(a, b);
    if (chroma < 0.025 || lightness < 0.16 || lightness > 0.96) continue;
    const slot = votes[Math.floor(((Math.atan2(b, a) / (2 * Math.PI) + 1) % 1) * votes.length)];
    const weight = chroma * chroma;
    slot.weight += weight;
    slot.a += a * weight;
    slot.b += b * weight;
  }
  const best = votes.reduce((top, slot) => (slot.weight > top.weight ? slot : top));
  if (!best.weight) return null;
  const a = best.a / best.weight;
  const b = best.b / best.weight;
  return { hue: ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360, chroma: Math.hypot(a, b) };
}

async function read(url) {
  const image = new Image();
  image.crossOrigin = 'anonymous';
  image.src = readableUrl(url);
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.drawImage(image, 0, 0, SIZE, SIZE);
  const found = dominantHue(context.getImageData(0, 0, SIZE, SIZE).data);
  if (!found) return null;
  const chroma = Math.min(0.13, Math.max(0.06, found.chroma));
  const tint = `${chroma.toFixed(3)} ${found.hue.toFixed(0)}`;
  return `light-dark(oklch(50% ${tint}), oklch(82% ${tint}))`;
}

/** Resolves to a colour, or null when the picture is grey or cannot be read. */
export function artColor(url) {
  if (!url) return Promise.resolve(null);
  if (!cache.has(url)) cache.set(url, read(url).catch(() => null));
  return cache.get(url);
}

/** Tint the page with a picture's colour; returns a function that cancels a late answer. */
export function tintPage(url) {
  if (!getSettings().tint) return undefined;
  let current = true;
  artColor(url).then((color) => {
    if (!current) return;
    if (color) document.documentElement.style.setProperty('--art', color);
    else document.documentElement.style.removeProperty('--art');
  });
  return () => { current = false; };
}
