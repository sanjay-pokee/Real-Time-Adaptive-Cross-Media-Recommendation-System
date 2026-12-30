import { Info } from 'lucide-react';

/**
 * The advisory a regulated domain carries, word for word as the backend sent it.
 * role="status" and not "alert": it is standing context for the results, not an error.
 */
export default function AdvisoryBanner({ advisory }) {
  if (!advisory) return null;
  return (
    <p role="status" className="panel-flat flex items-start gap-3 px-5 py-4 text-[0.9375rem] text-ink-muted">
      <Info size={19} className="mt-0.5 flex-none text-warn" aria-hidden="true" />
      {advisory}
    </p>
  );
}
