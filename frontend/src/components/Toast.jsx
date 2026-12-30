import { CheckCircle, Info, X, XCircle } from 'lucide-react';
import { useEffect, useRef } from 'react';

const TONES = {
  success: { Icon: CheckCircle, color: 'var(--ok)' },
  error: { Icon: XCircle, color: 'var(--bad)' },
  info: { Icon: Info, color: 'var(--ink-muted)' },
};

/**
 * Short messages at the bottom of the screen.
 *
 * A popover, because a title page is a modal dialog and nothing outside the top
 * layer can be drawn over one. Reopening it on each new message puts it on top.
 */
export default function Toast({ toasts = [], onDismiss }) {
  const ref = useRef(null);
  const newest = toasts.at(-1)?.id;

  useEffect(() => {
    const node = ref.current;
    if (!node?.showPopover) return;
    if (node.matches(':popover-open')) node.hidePopover();
    if (newest) node.showPopover();
  }, [newest]);

  return (
    <div
      ref={ref}
      popover="manual"
      role="status"
      className="pointer-events-none fixed inset-auto bottom-24 left-1/2 m-0 w-[min(100%-2rem,26rem)] -translate-x-1/2 border-0 bg-transparent p-0 text-ink lg:bottom-8"
    >
      <div className="grid gap-2">
        {toasts.map((toast) => <ToastItem key={toast.id} toast={toast} onDismiss={onDismiss} />)}
      </div>
    </div>
  );
}

function ToastItem({ toast, onDismiss }) {
  useEffect(() => {
    const timer = setTimeout(() => onDismiss(toast.id), toast.duration || 3800);
    return () => clearTimeout(timer);
  }, [toast.id, toast.duration, onDismiss]);

  const { Icon, color } = TONES[toast.type] || TONES.info;
  return (
    <div className="rise pointer-events-auto rounded-[20px] bg-surface-3 shadow-[0_20px_60px_-10px_rgb(0_0_0/0.9),inset_0_0_0_1px_var(--line)]">
      <div className="flex items-center gap-3 py-2 pl-5 pr-2">
        <Icon size={20} className="flex-none" style={{ color }} aria-hidden="true" />
        <p className="min-w-0 flex-1 text-[0.9375rem]">
          {toast.title && <span className="block font-semibold">{toast.title}</span>}
          {toast.message}
        </p>
        <button type="button" onClick={() => onDismiss(toast.id)} className="btn btn-ghost btn-icon" aria-label="Dismiss"><X size={18} aria-hidden="true" /></button>
      </div>
    </div>
  );
}
