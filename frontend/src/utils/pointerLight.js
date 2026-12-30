/**
 * Where the pointer is on the control under it, as CSS variables: --mx and --my
 * place the light on its glass, --dx and --dy (-0.5 to 0.5) let it lean over.
 */
const LIT = '.btn, .glass-btn, .pill, .studio-tile, .service, .card-link';

function follow(event) {
  const control = event.target.closest?.(LIT);
  if (!control) return;
  const box = control.getBoundingClientRect();
  const x = event.clientX - box.left;
  const y = event.clientY - box.top;
  control.style.setProperty('--mx', `${x.toFixed(1)}px`);
  control.style.setProperty('--my', `${y.toFixed(1)}px`);
  control.style.setProperty('--dx', (x / box.width - 0.5).toFixed(3));
  control.style.setProperty('--dy', (y / box.height - 0.5).toFixed(3));
}

export function startPointerLight() {
  document.addEventListener('pointermove', follow, { passive: true });
  // A tap has no movement before it.
  document.addEventListener('pointerdown', follow, { passive: true });
}
