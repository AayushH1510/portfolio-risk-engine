// Efficient frontier data for the tab: the boundary curve, the Sharpe colour
// ramp, the weight table and the sentences about them. Pure functions,
// tested in frontier.test.js.
import { luminance } from './corrColor.js'
import { fmtInt, fmtPct, fmtRatio, isNum } from './format.js'

// The efficient boundary of the simulated cloud: its upper hull from the
// minimum-variance point to the highest-return point. A hull segment between
// two simulated mixes is reachable by blending them (the blend's volatility is
// at most the line, its return close to it), and the hull rises from left to
// right by construction, so the curve never turns back down into the
// inefficient lower branch the way a per-bucket maximum did.
export function efficientBoundary(vols, returns) {
  const n = Math.min(vols?.length ?? 0, returns?.length ?? 0)
  if (!n) return []
  let iMin = 0
  let iTop = 0
  for (let i = 1; i < n; i++) {
    if (vols[i] < vols[iMin] || (vols[i] === vols[iMin] && returns[i] > returns[iMin])) iMin = i
    if (returns[i] > returns[iTop]) iTop = i
  }
  const start = { v: vols[iMin], r: returns[iMin] }
  const end = { v: vols[iTop], r: returns[iTop] }
  if (end.r <= start.r || end.v <= start.v) return [start]

  // Points between the two ends that sit above the start, by volatility.
  const pts = []
  for (let i = 0; i < n; i++) {
    if (vols[i] > start.v && vols[i] < end.v && returns[i] > start.r) pts.push({ v: vols[i], r: returns[i] })
  }
  pts.sort((a, b) => a.v - b.v || b.r - a.r)

  // Andrew's monotone chain, upper half only.
  const cross = (o, a, b) => (a.v - o.v) * (b.r - o.r) - (a.r - o.r) * (b.v - o.v)
  const hull = [start]
  for (const p of [...pts, end]) {
    while (hull.length >= 2 && cross(hull[hull.length - 2], hull[hull.length - 1], p) >= 0) hull.pop()
    hull.push(p)
  }
  return hull
}

// Sharpe ramp from DESIGN.md, interpolated in oklch, with the dark end raised
// so the lowest-Sharpe dots still reach 3:1 on --surface-2.
export const RAMP = [[0.52, 0.08, 50], [0.62, 0.11, 55], [0.90, 0.06, 85]]
export const RAMP_CSS = `linear-gradient(to right in oklch, ${RAMP.map(([l, c, h]) => `oklch(${l} ${c} ${h})`).join(', ')})`
export function rampAt(t) {
  const p = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * 2
  const i = p < 1 ? 0 : 1
  return RAMP[i].map((v, k) => v + (RAMP[i + 1][k] - v) * (p - i))
}
export const rampCss = t => { const [l, c, h] = rampAt(t); return `oklch(${l.toFixed(3)} ${c.toFixed(3)} ${h.toFixed(1)})` }
export const rampLuminance = t => luminance(rampAt(t))

// One row per holding: your weight, the best-Sharpe mix, the lowest-risk mix.
export function weightRows(tickers, weights, best, minVar) {
  return (tickers ?? []).map((t, i) => {
    const yours = isNum(weights?.[i]) ? weights[i] : null
    const optimal = isNum(best?.[t]) ? best[t] : null
    return {
      ticker: t,
      yours,
      optimal,
      minVar: isNum(minVar?.[t]) ? minVar[t] : null,
      change: isNum(yours) && isNum(optimal) ? optimal - yours : null,
    }
  })
}

// The tab's four metric cards. `ready` marks the one that needs no simulation.
export function frontierCards({ you, best, minVar, n }) {
  const loss = v => (isNum(v) && v < 0 ? 'bad' : 'neutral')
  return [
    { key: 'sharpe_ratio', label: 'Your Sharpe', value: fmtRatio(you.sharpe), tone: loss(you.sharpe), sub: `${fmtPct(you.ret)} return at ${fmtPct(you.vol)} risk`, ready: true },
    { key: 'best_sharpe', label: 'Best Sharpe', value: fmtRatio(best?.sharpe), tone: loss(best?.sharpe), sub: `${fmtPct(best?.ret)} return at ${fmtPct(best?.vol)} risk` },
    { key: 'lowest_risk', label: 'Lowest risk', value: fmtPct(minVar?.vol), sub: `Returning ${fmtPct(minVar?.ret)} a year` },
    { key: 'mixes', label: 'Mixes simulated', value: fmtInt(n), sub: 'Random long-only weights' },
  ]
}

const b = s => `<strong>${s}</strong>`
const pct0 = v => fmtPct(v, { digits: 0 })

// The insight under the metrics. HTML, built only from numbers and tickers.
// tone: 'warning' for a large Sharpe gap, otherwise 'neutral' (never 'good':
// mint is for interaction).
export function frontierInsight({ yourSharpe, yourVol, best, minVar, rows, n }) {
  const count = isNum(n) ? `${n.toLocaleString('en-US')} simulated mixes` : 'simulated mixes'
  if (!isNum(best?.sharpe)) return { tone: 'neutral', text: 'There are not enough simulated mixes to compare.' }
  const parts = []
  const gap = isNum(yourSharpe) ? best.sharpe - yourSharpe : null

  if (!isNum(yourSharpe)) {
    parts.push(`The best of the ${count} has a Sharpe ratio of ${b(fmtRatio(best.sharpe))}.`)
  } else if (gap <= 0.005) {
    parts.push(`Your mix is as efficient as the best of the ${count}: a Sharpe ratio of ${b(fmtRatio(yourSharpe))} against ${b(fmtRatio(best.sharpe))}.`)
  } else {
    parts.push(`The best of the ${count} has a Sharpe ratio of ${b(fmtRatio(best.sharpe))}, against ${b(fmtRatio(yourSharpe))} for yours.`)
    const top = [...(rows ?? [])]
      .filter(r => isNum(r.change) && pct0(r.yours) !== pct0(r.optimal))
      .sort((x, y) => Math.abs(y.change) - Math.abs(x.change))[0]
    if (top) parts.push(`The biggest change on the way there: ${b(`${top.change > 0 ? 'raise' : 'cut'} ${top.ticker} from ${pct0(top.yours)} to ${pct0(top.optimal)}`)}.`)
    if (isNum(yourVol) && isNum(best.vol)) {
      const d = best.vol - yourVol
      const risk = Math.abs(d) < 0.005 ? 'about the same risk as yours' : `${d > 0 ? 'more' : 'less'} risk than yours (${fmtPct(best.vol)} against ${fmtPct(yourVol)} volatility)`
      parts.push(`It takes ${risk}.`)
    }
  }

  if (best.sharpe < 0) parts.push('Every mix earned less than the 4.5% risk-free rate over this period, so even the best has a negative Sharpe ratio.')
  if (isNum(minVar?.vol) && isNum(minVar?.ret)) parts.push(`The lowest-risk mix had ${fmtPct(minVar.vol)} volatility and returned ${fmtPct(minVar.ret)} a year.`)
  parts.push('These are the best mixes for the past period, not a forecast.')

  return { tone: isNum(gap) && gap >= 0.2 ? 'warning' : 'neutral', text: parts.join(' ') }
}
