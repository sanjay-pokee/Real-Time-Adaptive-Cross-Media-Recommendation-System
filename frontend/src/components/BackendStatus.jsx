import { Loader2, RefreshCw } from 'lucide-react';

export default function BackendStatus({ status, onRetry }) {
  if (status === 'checking') {
    return <span className="flex items-center gap-2 text-sm text-ink-muted"><Loader2 size={15} className="animate-spin" aria-hidden="true" /> Connecting</span>;
  }
  const online = status === 'online';
  return (
    <span className="flex items-center gap-2 text-sm text-ink-muted">
      <span className={`h-2 w-2 rounded-full ${online ? 'bg-ok' : 'bg-bad'}`} aria-hidden="true" />
      {online ? 'Engine running' : 'Engine not answering'}
      {!online && onRetry && (
        <button type="button" onClick={onRetry} className="btn btn-ghost btn-icon h-9 w-9" aria-label="Try again"><RefreshCw size={16} aria-hidden="true" /></button>
      )}
    </span>
  );
}
