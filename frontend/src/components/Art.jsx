import { useState } from 'react';
import { coverFor, monogram } from '../utils/cover';
import { backdropArt, isProductPhoto, posterArt } from '../utils/images';

/**
 * A title's picture, at the sharpest size the screen shows.
 *
 * It fades in over a stand-in: the item's own colours, or with `preview` a tiny
 * copy of the same picture. One that fails to load leaves the title's initials.
 */
export default function Art({
  item, wide = false, sizes, preview = false, priority = false, className = '', imgClassName = '', children, ...rest
}) {
  const art = (wide && backdropArt(item)) || posterArt(item);
  const [state, setState] = useState({ src: null, status: 'loading' });
  const status = state.src === art?.src ? state.status : 'loading';
  const product = !wide && isProductPhoto(item);
  const settle = (next) => setState({ src: art.src, status: next });

  return (
    <span
      className={`art-frame block ${product && status !== 'failed' ? 'art-product' : ''} ${className}`}
      style={product && status !== 'failed' ? undefined : { background: coverFor(item).background }}
      {...rest}
    >
      {(!art || status === 'failed') && (
        <span className="display absolute inset-0 flex items-center justify-center p-3 text-center text-3xl text-white/85" aria-hidden="true">
          {monogram(item.title)}
        </span>
      )}
      {art && status !== 'failed' && (
        <>
          {preview && art.preview !== art.src && status !== 'ready' && (
            <img src={art.preview} alt="" className="absolute inset-0 h-full w-full scale-105 object-cover blur-md" />
          )}
          <img
            // Already complete when it comes from the cache, before onLoad is attached.
            ref={(node) => { if (node?.complete && node.naturalWidth && status !== 'ready') settle('ready'); }}
            src={art.src}
            srcSet={art.srcSet}
            sizes={sizes}
            alt=""
            decoding="async"
            loading={priority ? undefined : 'lazy'}
            fetchPriority={priority ? 'high' : undefined}
            data-ready={status === 'ready'}
            onLoad={() => settle('ready')}
            onError={() => settle('failed')}
            className={`art-img absolute inset-0 h-full w-full ${product ? 'object-contain p-[9%]' : 'object-cover'} ${imgClassName}`}
          />
        </>
      )}
      {children}
    </span>
  );
}
