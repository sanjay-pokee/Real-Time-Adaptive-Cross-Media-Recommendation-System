import { useEffect, useState } from 'react';

const PATIENCE_MS = 900;

/** Films have short names. A shop listing can run to 200 characters, and at full size it would be the whole page. */
function sizeFor(title) {
  if (title.length > 80) return 'text-[clamp(1.35rem,2vw,1.9rem)] !leading-[1.22]';
  return title.length > 34 ? 'text-[clamp(2rem,3.9vw,3.8rem)]' : 'text-[clamp(2.5rem,5.6vw,5.4rem)]';
}

/**
 * A title in its own lettering, or in ours when it has none.
 *
 * `logo` is null while it is being looked up. The space is held for a moment so
 * the text does not appear and then get swapped for the picture of it.
 */
export default function TitleLogo({ title, logo, as: Tag = 'h1', className = '' }) {
  const [state, setState] = useState('waiting');

  useEffect(() => {
    if (state !== 'waiting') return undefined;
    const timer = setTimeout(() => setState('text'), PATIENCE_MS);
    return () => clearTimeout(timer);
  }, [state]);

  const showText = state === 'text' || (logo !== null && !logo);
  return (
    <Tag className={`flex min-h-[clamp(84px,13vw,168px)] items-end ${className}`}>
      {showText ? (
        <span className={`display ${sizeFor(title)}`}>{title}</span>
      ) : (
        <>
          <span className="sr-only">{title}</span>
          {logo && (
            <img
              src={logo}
              alt=""
              onLoad={() => setState('logo')}
              onError={() => setState('text')}
              className="max-h-[clamp(84px,13vw,168px)] max-w-[min(74vw,480px)] object-contain object-left-bottom drop-shadow-[0_4px_24px_rgb(0_0_0/0.55)] transition-opacity duration-500"
              style={{ opacity: state === 'logo' ? 1 : 0 }}
            />
          )}
        </>
      )}
    </Tag>
  );
}
