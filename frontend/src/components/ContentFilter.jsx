import { contentTypeLabel } from '../utils/contentTypes';

/**
 * Narrow what is shown to one content type. The list follows the chosen domain,
 * so picking Health does not still offer Films.
 */
export default function ContentFilter({ value, onChange, contentTypes = [], label = 'Show only', className = '' }) {
  return (
    <div role="group" aria-label={label} className={`flex gap-2 ${className}`}>
      {[null, ...contentTypes].map((type) => (
        <button key={String(type)} type="button" className="pill flex-none" aria-pressed={type === value} onClick={() => type !== value && onChange(type)}>
          {type === null ? 'All' : contentTypeLabel(type)}
        </button>
      ))}
    </div>
  );
}
