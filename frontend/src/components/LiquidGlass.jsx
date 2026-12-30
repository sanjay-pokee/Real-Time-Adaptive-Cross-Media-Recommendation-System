import { useEffect, useId, useRef, useState } from 'react';

/**
 * Glass that bends what is behind it.
 *
 * Blur alone reads as frosted plastic. Real glass is thicker at its rim, so it
 * pulls the picture behind it inwards there. A small map drawn for this exact
 * shape says how far to bend each pixel, and an SVG filter applies it to the
 * backdrop. Only Chromium runs SVG filters on a backdrop; other browsers, and
 * slower machines, keep the plain frosted layer from globals.css.
 *
 * Used for the menu, the search box and the few buttons that float over a
 * picture, and nowhere else: each one redraws whatever moves behind it.
 */
const canBend = (() => {
  if (typeof window === 'undefined') return false;
  const chromium = navigator.userAgentData?.brands?.some(({ brand }) => brand === 'Chromium');
  const strong = (navigator.hardwareConcurrency || 8) > 4 && (navigator.deviceMemory || 8) > 4;
  return Boolean(chromium) && strong && !window.matchMedia('(prefers-reduced-transparency: reduce)').matches;
})();

/** Red and green say how far right and down to look; mid-grey means straight through. */
function lensMap(width, height, radius, rim) {
  const canvas = document.createElement('canvas');
  // Half size is plenty: the filter smooths it back up.
  const w = Math.max(2, Math.round(width / 2));
  const h = Math.max(2, Math.round(height / 2));
  canvas.width = w;
  canvas.height = h;
  const context = canvas.getContext('2d');
  const image = context.createImageData(w, h);
  const r = Math.min(radius, width / 2, height / 2) / 2;
  const depth = rim / 2;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      // Distance from this pixel to the edge of the rounded rectangle.
      const px = x + 0.5 - w / 2;
      const py = y + 0.5 - h / 2;
      const qx = Math.abs(px) - (w / 2 - r);
      const qy = Math.abs(py) - (h / 2 - r);
      const outside = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
      const inside = r - outside - Math.min(Math.max(qx, qy), 0);
      const bend = Math.max(0, 1 - Math.max(inside, 0) / depth) ** 2;
      let nx = 0;
      let ny = 0;
      if (qx > 0 && qy > 0) {
        nx = (Math.sign(px) * qx) / (outside || 1);
        ny = (Math.sign(py) * qy) / (outside || 1);
      } else if (qx > qy) nx = Math.sign(px);
      else ny = Math.sign(py);
      const index = (y * w + x) * 4;
      image.data[index] = 128 - nx * bend * 127;
      image.data[index + 1] = 128 - ny * bend * 127;
      image.data[index + 2] = 128;
      image.data[index + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  return canvas.toDataURL();
}

export default function LiquidGlass({
  as: Tag = 'div', radius = 999, rim = 22, bend = 58, blur = 3, className = '', style, children, ...rest
}) {
  const ref = useRef(null);
  const id = `lens-${useId().replace(/\W/g, '')}`;
  const [lens, setLens] = useState(null);

  useEffect(() => {
    if (!canBend || !ref.current) return undefined;
    let frame = 0;
    const observer = new ResizeObserver(([entry]) => {
      const box = entry.borderBoxSize[0];
      const width = Math.round(box.inlineSize);
      const height = Math.round(box.blockSize);
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (width < 8 || height < 8) return;
        setLens((current) => (
          current?.width === width && current.height === height
            ? current
            : { width, height, map: lensMap(width, height, radius, rim) }
        ));
      });
    });
    observer.observe(ref.current);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [radius, rim]);

  return (
    <Tag ref={ref} className={`glass ${className}`} style={{ borderRadius: radius, ...style }} {...rest}>
      {lens && (
        <svg aria-hidden="true" width="0" height="0" className="absolute">
          <filter
            id={id} x="0" y="0" width={lens.width} height={lens.height}
            filterUnits="userSpaceOnUse" primitiveUnits="userSpaceOnUse" colorInterpolationFilters="sRGB"
          >
            <feImage href={lens.map} x="0" y="0" width={lens.width} height={lens.height} preserveAspectRatio="none" result="map" />
            <feGaussianBlur in="SourceGraphic" stdDeviation={blur} result="soft" />
            <feDisplacementMap in="soft" in2="map" scale={bend} xChannelSelector="R" yChannelSelector="G" result="bent" />
            <feColorMatrix in="bent" type="saturate" values="1.55" />
          </filter>
        </svg>
      )}
      <span className="glass-lens" aria-hidden="true" style={lens ? { backdropFilter: `url(#${id})` } : undefined} />
      {children}
    </Tag>
  );
}

/** A button made of the same glass. */
export function GlassButton({ className = '', ...rest }) {
  return <LiquidGlass as="button" type="button" rim={15} bend={42} blur={2} className={`glass-btn ${className}`} {...rest} />;
}
