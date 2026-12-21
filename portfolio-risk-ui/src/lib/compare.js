// Data and text for the Compare tab. Portfolio A is the main analysis and can
// be the summary response only; portfolio B is a full one, or null before the
// first comparison. Everything here accepts either being incomplete.
import { winner } from './compareMetrics.js'
import { averageCorrelation } from './correlation.js'
import { fmtPct, fmtRatio, isNum } from './format.js'

// explain is the key in content/metricExplanations.js.
const METRICS = [
  { key: 'return',     explain: 'annual_return', label: 'Annual return', get: d => d?.annualised_return },
  { key: 'volatility', explain: 'volatility',    label: 'Volatility',    get: d => d?.annualised_volatility },
  { key: 'sharpe',     explain: 'sharpe_ratio',  label: 'Sharpe ratio',  get: d => d?.sharpe_ratio, ratio: true },
  { key: 'sortino',    explain: 'sortino_ratio', label: 'Sortino ratio', get: d => d?.sortino_ratio, ratio: true },
  { key: 'drawdown',   explain: 'max_drawdown',  label: 'Max drawdown',  get: d => d?.max_drawdown },
  { key: 'var95',      explain: 'var_95',        label: 'VaR 95%',       get: d => d?.var_cvar?.var_pct },
  { key: 'cvar95',     explain: 'cvar_95',       label: 'CVaR 95%',      get: d => d?.var_cvar?.cvar_pct },
  { key: 'correlation', explain: 'average_correlation', label: 'Correlation',  get: averageCorrelation, ratio: true },
  { key: 'beta',       explain: 'beta',          label: 'Beta',          get: d => d?.beta_alpha?.beta, ratio: true, optional: true },
  { key: 'alpha',      explain: 'alpha',         label: 'Alpha',         get: d => d?.beta_alpha?.alpha, optional: true },
]

const growth = (mc, key) => (isNum(mc?.[key]) && mc.portfolio_value > 0 ? mc[key] / mc.portfolio_value - 1 : null)

// As a change from the start, so portfolios of different sizes compare fairly.
const MC_METRICS = [
  { key: 'mc_median', explain: 'median_outcome',   label: 'Median outcome',       get: m => growth(m, 'p50_final') },
  { key: 'mc_bad',    explain: 'bad_year',         label: 'Bad year (5th)',       get: m => growth(m, 'p5_final') },
  { key: 'mc_good',   explain: 'good_year',        label: 'Good year (95th)',     get: m => growth(m, 'p95_final') },
  { key: 'mc_profit', explain: 'chance_of_profit', label: 'Chance of profit',     get: m => m?.prob_profit },
  { key: 'mc_loss',   explain: 'chance_of_loss',   label: 'Chance of a 10% loss', get: m => m?.prob_loss_10pct },
]

// The difference is taken between the figures as shown (one decimal of a
// percent, two of a ratio), so every line of the table adds up.
const shown = (v, ratio) => {
  const p = ratio ? 100 : 1000
  return (Math.sign(v) * Math.round(Math.abs(v) * p)) / p
}

function rowsFor(metrics, a, b) {
  return metrics.map(({ get, ...m }) => {
    const [av, bv] = [get(a), get(b)].map(v => (isNum(v) ? v : null))
    return { ...m, a: av, b: bv, diff: av != null && bv != null ? shown(bv, m.ratio) - shown(av, m.ratio) : null, better: winner(av, bv, m.key) }
  })
}

// Beta and alpha only mean something side by side when both were measured
// against the same benchmark. A can be rerun with another one after B.
export const sameBenchmark = (a, b) => !!a?.beta_alpha && !!b?.beta_alpha && a.benchmark === b.benchmark

// Before B has run, A shows the rows it has.
export const compareRows = (a, b) =>
  rowsFor(METRICS, a, b).filter(r => !r.optional || (b ? sameBenchmark(a, b) : r.a != null))
export const monteCarloRows = (a, b) => rowsFor(MC_METRICS, a, b)

export const hasMonteCarlo = d => !!d?.monte_carlo?.percentile_50?.length

const byDate = s => new Map((s?.dates ?? []).map((d, i) => [d, s.values?.[i]]))

// Both portfolios (and the benchmark) on the dates they share. When they were
// run over different periods, each line restarts from zero on the first shared
// date, otherwise the longer one would carry a head start.
export function mergeGrowth(a, b) {
  const as = a?.cumulative_returns
  const bs = b?.cumulative_returns
  const [am, bm, benchm] = [as, bs, a?.benchmark_cumulative].map(byDate)
  const dates = (as?.dates ?? []).filter(d => !b || bm.has(d))
  const rebased = !!b && dates.length > 0 && as.dates[0] !== bs.dates[0]
  const at = map => {
    const start = rebased ? map.get(dates[0]) : 0
    return d => {
      const v = map.get(d)
      if (!isNum(v) || !isNum(start) || start <= -1) return null
      return rebased ? (1 + v) / (1 + start) - 1 : v
    }
  }
  const [fa, fb, fbench] = [am, bm, benchm].map(at)
  return { rebased, rows: dates.map(d => ({ date: d, a: fa(d), b: b ? fb(d) : null, bench: fbench(d) })) }
}

// Median paths as a change from each portfolio's own starting value.
export function mergeMedians(a, b) {
  if (!hasMonteCarlo(a) || !hasMonteCarlo(b)) return []
  const [ma, mb] = [a.monte_carlo, b.monte_carlo]
  const n = Math.min(ma.percentile_50.length, mb.percentile_50.length)
  const pct = (m, i) => (m.portfolio_value > 0 ? m.percentile_50[i] / m.portfolio_value - 1 : null)
  return Array.from({ length: n }, (_, i) => ({ day: i, a: pct(ma, i), b: pct(mb, i) }))
}

export const samePeriod = (a, b) => a?.period?.start === b?.period?.start && a?.period?.end === b?.period?.end

const strong = v => `<strong>${v}</strong>`

export function compareInsight(a, b) {
  const rows = compareRows(a, b)
  const scored = rows.filter(r => r.key !== 'beta' && r.diff != null)
  if (!scored.length) return { tone: 'neutral', text: 'There is not enough data to compare the two.' }
  const wins = side => scored.filter(r => r.better === side).length
  const [wa, wb] = [wins('A'), wins('B')]
  const of = `of ${scored.length} measures`
  const get = key => rows.find(r => r.key === key)
  const ret = get('return')
  const sharpe = get('sharpe')

  const parts = [wa === wb
    ? `The two are level: each is ahead on ${strong(wa)} ${of}.`
    : `${strong(wa > wb ? 'Portfolio A' : 'Portfolio B')} is ahead on ${strong(Math.max(wa, wb))} ${of}.`]
  if (ret.diff != null) {
    const ratios = sharpe.diff == null ? '' : `, with Sharpe ratios of ${strong(fmtRatio(sharpe.a))} and ${strong(fmtRatio(sharpe.b))}`
    parts.push(`A returned ${strong(fmtPct(ret.a))} a year and B ${strong(fmtPct(ret.b))}${ratios}.`)
    if (ret.better && sharpe.better && ret.better !== sharpe.better) {
      parts.push(`${ret.better} earned more, but ${sharpe.better} earned more for the risk it took.`)
    }
  }
  const median = monteCarloRows(a?.monte_carlo, b?.monte_carlo)[0]
  if (median.diff != null) {
    parts.push(`Monte Carlo median after a year: ${strong(fmtPct(median.a, { signed: true }))} for A, ${strong(fmtPct(median.b, { signed: true }))} for B.`)
  }
  const mismatch = !samePeriod(a, b)
  if (mismatch) parts.push('They were run over different periods, so part of the gap comes from the dates rather than the holdings.')
  const bothLost = ret.a != null && ret.b != null && ret.a < 0 && ret.b < 0
  return { tone: bothLost ? 'bad' : mismatch ? 'warning' : 'neutral', text: parts.join(' ') }
}
