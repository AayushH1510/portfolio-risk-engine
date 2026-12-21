// Cell colours for the correlation matrix (DESIGN.md, Charts). A ramp in
// oklch from --surface-3 at 0 to a warm brown at +1, so holdings that move
// together read warmer, and toward --series-2 for negative values. Lightness
// and chroma are interpolated; the hue is the end colour's, which is invisible
// at the start's near-zero chroma. Text switches to --bg on light cells.

const SURFACE_3 = [0.225, 0.012]
const WARM = [0.62, 0.11, 55]
const COOL = [0.74, 0.09, 245]
const TEXT_1 = [0.96, 0.01, 80]
const BG = [0.145, 0.008, 45]

// Relative luminance (WCAG) of an oklch colour.
export function luminance([L, C, h]) {
  const a = C * Math.cos((h * Math.PI) / 180)
  const b = C * Math.sin((h * Math.PI) / 180)
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3
  const clip = v => Math.min(1, Math.max(0, v))
  const r = clip(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s)
  const g = clip(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s)
  const bl = clip(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)
  return 0.2126 * r + 0.7152 * g + 0.0722 * bl
}

export const contrast = (x, y) => {
  const [hi, lo] = [luminance(x), luminance(y)].sort((p, q) => q - p)
  return (hi + 0.05) / (lo + 0.05)
}

const best = cell => Math.max(contrast(cell, BG), contrast(cell, TEXT_1))

// The cell colour for a correlation in [-1, 1], as oklch [L, C, h]. Around the
// lightness where bone and --bg text read equally (about 4.47:1 each) no text
// colour reaches 4.5:1, so cells there move just out of that band.
export function corrCell(v) {
  const t = Math.min(1, Math.abs(Number.isFinite(v) ? v : 0))
  const [L, C, h] = v < 0 ? COOL : WARM
  const cell = [SURFACE_3[0] + (L - SURFACE_3[0]) * t, SURFACE_3[1] + (C - SURFACE_3[1]) * t, h]
  if (best(cell) >= 4.5) return cell
  const step = contrast(cell, BG) > contrast(cell, TEXT_1) ? 0.002 : -0.002
  while (best(cell) < 4.5) cell[0] += step
  return cell
}

const css = ([L, C, h]) => `oklch(${L.toFixed(3)} ${C.toFixed(3)} ${h})`

// { background, color } for a cell: whichever text colour reads better.
export function corrStyle(v) {
  const cell = corrCell(v)
  const light = contrast(cell, BG) > contrast(cell, TEXT_1)
  return { background: css(cell), color: light ? 'var(--bg)' : 'var(--text-1)' }
}

export const corrTextContrast = v => best(corrCell(v))
