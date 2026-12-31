/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['var(--font-sans)'], display: ['var(--font-display)'] },
      // Every colour is a CSS variable from globals.css.
      colors: {
        bg: 'var(--bg)',
        surface: { DEFAULT: 'var(--surface)', 2: 'var(--surface-2)', 3: 'var(--surface-3)', hover: 'var(--surface-hover)' },
        // Tinted layers: bg-over/10 is a tenth of the ink's own grey, on either ground.
        over: 'color-mix(in oklab, var(--over) calc(<alpha-value> * 100%), transparent)',
        solid: { DEFAULT: 'var(--solid)', on: 'var(--on-solid)' },
        line: { DEFAULT: 'var(--line)', strong: 'var(--line-strong)' },
        ink: { DEFAULT: 'var(--ink)', muted: 'var(--ink-muted)', faint: 'var(--ink-faint)' },
        accent: { DEFAULT: 'var(--accent)', soft: 'var(--accent-soft)', ink: 'var(--accent-ink)' },
        art: 'var(--art)',
        ok: 'var(--ok)',
        warn: 'var(--warn)',
        bad: 'var(--bad)',
      },
    },
  },
  plugins: [],
};
