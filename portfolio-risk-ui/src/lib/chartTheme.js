// The one set of chart styles for every Recharts chart in the app (DESIGN.md,
// Charts). Spread these onto the Recharts elements; the React parts (tooltip,
// square marker) are in components/ChartParts.jsx.
import { fmtDay, fmtMoney, fmtMonth, fmtPct } from './format'
import { computeYDomain } from './chartDomain'
import { stepDigits } from './canvasLabels'
import { prefersReducedMotion } from './pointer'

export const CHART_MARGIN = { top: 6, right: 26, bottom: 0, left: 0 }

export const GRID = { vertical: false, stroke: 'var(--line-1)' }

const AXIS = {
  tick: { fill: 'var(--text-3)', fontSize: 10, fontFamily: 'var(--font-num)' },
  tickLine: false,
  axisLine: false,
}
export const X_AXIS = { ...AXIS, interval: 'preserveStartEnd', minTickGap: 28, height: 22 }
export const Y_AXIS = { ...AXIS, width: 44 }

export const pctTick = v => fmtPct(v, { digits: 0 })
function niceTicks(min, max, rough) {
  const power = Math.pow(10, Math.floor(Math.log10(rough)))
  const step = [1, 2, 2.5, 5, 10].find(m => m * power >= rough * 0.999) * power
  const first = Math.floor(min / step + 1e-9)
  const last = Math.ceil(max / step - 1e-9)
  return { step, ticks: Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step) }
}
// Domain, ticks and labels for a percent axis: round steps that always include
// zero. Recharts' own 'auto' gives steps like 10.5%, which round to labels that
// are wrong (21%, 11%, 0%).
export function pctAxis(rows, keys, count = 4) {
  const [lo, hi] = computeYDomain(rows, keys, 0)
  if (typeof lo !== 'number') return { tickFormatter: pctTick }
  const min = Math.min(lo, 0)
  const max = Math.max(hi, 0)
  const { step, ticks } = niceTicks(min, max, Math.max((max - min) / count, 0.0005))
  const digits = stepDigits(step)
  return { domain: [ticks[0], ticks[ticks.length - 1]], ticks, interval: 0, tickFormatter: v => fmtPct(v, { digits }) }
}
// The same for a dollar axis, which starts near the lowest value instead of zero.
export function moneyAxis(rows, keys, count = 4) {
  const [lo, hi] = computeYDomain(rows, keys, 0)
  if (typeof lo !== 'number') return { tickFormatter: fmtMoney }
  const { ticks } = niceTicks(lo, hi, Math.max((hi - lo) / count, 1))
  return { domain: [ticks[0], ticks[ticks.length - 1]], ticks, interval: 0, tickFormatter: fmtMoney }
}
// A dollar axis fitted to the data's own range, padded a little, with round
// ticks inside it: for charts whose data must fill the height (the Monte
// Carlo paths), where rounding the ends out to ticks would waste a fifth of it.
export function moneyAxisFit(lo, hi, count = 6, pad = 0.03) {
  const span = hi - lo || Math.abs(hi) || 1
  const min = lo - span * pad
  const max = hi + span * pad
  const { ticks } = niceTicks(min, max, Math.max((max - min) / count, 1))
  return { domain: [min, max], ticks: ticks.filter(t => t >= min && t <= max), interval: 0, tickFormatter: fmtMoney }
}
// Day and month for up to about a year of daily rows, month and year beyond it.
export const dateTickFor = rows => (rows.length > 280 ? fmtMonth : fmtDay)

// "Now", "3 mo", ... "12 mo" for a year of trading days.
export function monthTicks(lastDay) {
  const ticks = [0, 1, 2, 3, 4].map(q => Math.round((q / 4) * lastDay))
  const label = d => (d === 0 ? 'Now' : `${Math.round((d / lastDay) * 12)} mo`)
  return { ticks, tickFormatter: label }
}

export const ZERO_LINE = { y: 0, stroke: 'rgb(246 241 234 / 0.16)', strokeDasharray: '4 4' }
export const CURSOR = { stroke: 'var(--line-strong)', strokeWidth: 1 }

const LINE = { type: 'linear', strokeWidth: 1.5, dot: false, strokeLinecap: 'butt', strokeLinejoin: 'round' }
export const SERIES = {
  portfolio: { ...LINE, stroke: 'var(--text-1)' },
  benchmark: { ...LINE, stroke: 'var(--text-4)', strokeDasharray: '5 4' },
  second:    { ...LINE, stroke: 'var(--series-2)' },
  caution:   { ...LINE, stroke: 'var(--caution)' },
  loss:      { ...LINE, stroke: 'var(--loss)' },
}
export const holdingSeries = i => ({ ...LINE, stroke: `var(--holding-${(i % 5) + 1})` })

// Fills are flat and carry no stroke of their own; the line is drawn over them.
const AREA = { type: 'linear', stroke: 'none', isAnimationActive: false, activeDot: false, tooltipType: 'none', legendType: 'none', fillOpacity: 1 }
export const AREAS = {
  portfolio: { ...AREA, fill: 'rgb(246 241 234 / 0.06)' },
  second:    { ...AREA, fill: 'var(--series-2)', fillOpacity: 0.06 },
  loss:      { ...AREA, fill: 'var(--loss-wash)' },
  caution:   { ...AREA, fill: 'var(--caution-wash)' },
}

// Lines draw left to right; fills fade in once the line has finished
// (.chart-area-fade in index.css).
export const drawIn = () => ({
  isAnimationActive: !prefersReducedMotion(),
  animationDuration: 700,
  animationEasing: 'ease-in-out',
})
