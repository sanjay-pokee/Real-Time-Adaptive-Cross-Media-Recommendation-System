import { useEffect } from 'react';

/** While the photograph in `ref` lies under the bar at the top, the page says so, and the bar takes light lettering in either theme. */
export function useOverArt(ref) {
  useEffect(() => {
    const page = document.documentElement;
    const observer = new IntersectionObserver(([entry]) => page.toggleAttribute('data-over-art', entry.isIntersecting), { rootMargin: '0px 0px -94% 0px' });
    observer.observe(ref.current);
    return () => {
      observer.disconnect();
      page.removeAttribute('data-over-art');
    };
  }, [ref]);
}
