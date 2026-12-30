import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';

/**
 * A native modal dialog that follows `open`.
 *
 * The browser makes the page behind it inert, keeps focus inside, closes it on
 * Esc or the back gesture and returns focus to whatever opened it.
 */
export default function Sheet({ open, onClose, title, side = false, outsideCloses = true, className = '', header = true, children }) {
  const ref = useRef(null);
  const close = useRef(onClose);
  useEffect(() => { close.current = onClose; }, [onClose]);

  useEffect(() => {
    const dialog = ref.current;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  useEffect(() => {
    const dialog = ref.current;
    const closed = () => close.current();
    // For browsers without `closedby`: a click outside the box lands on the dialog itself.
    const outside = (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
    };
    dialog.addEventListener('close', closed);
    if (outsideCloses && !('closedBy' in HTMLDialogElement.prototype)) dialog.addEventListener('click', outside);
    return () => {
      dialog.removeEventListener('close', closed);
      dialog.removeEventListener('click', outside);
    };
  }, [outsideCloses]);

  return (
    <dialog ref={ref} className={`sheet ${side ? 'sheet-side' : ''} ${className}`} aria-label={title} closedby={outsideCloses ? 'any' : 'closerequest'}>
      {header && (
        <div className="sticky top-0 z-10 flex items-center justify-between gap-3 bg-surface px-6 pb-3 pt-5">
          <h2 className="display text-2xl">{title}</h2>
          <button type="button" className="btn btn-ghost btn-icon -mr-2" onClick={() => ref.current.close()} aria-label="Close">
            <X size={20} aria-hidden="true" />
          </button>
        </div>
      )}
      {children}
    </dialog>
  );
}
