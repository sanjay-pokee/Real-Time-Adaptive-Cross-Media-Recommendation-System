/** The title of a page that has no picture on top, clear of the menu above it. */
export default function PageHeading({ title, note, children }) {
  return (
    <header className="gutter flex flex-wrap items-end justify-between gap-x-8 gap-y-5 pt-[calc(var(--nav-h)+2.25rem)]">
      <div className="min-w-0">
        <h1 className="display text-[clamp(2.1rem,4.4vw,4rem)]">{title}</h1>
        {note && <p className="mt-3 max-w-2xl text-lg text-ink-muted">{note}</p>}
      </div>
      {children}
    </header>
  );
}
