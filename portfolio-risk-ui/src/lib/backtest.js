// Backtest data for the tab: the series, the years a table needs and the
// sentences about them. Pure functions, tested in backtest.test.js.
import { fmtPct, isNum } from './format.js'

// Your portfolio bone, an equal split in a holding colour, the benchmark
// dashed --text-4 (DESIGN.md Charts).
export const STRATEGY_KEYS = ['your_portfolio', 'equal_weight', 'sp500']
export const strategyMeta = benchmarkLabel => ({
  your_portfolio: { label: 'Your portfolio', color: 'var(--text-1)' },
  equal_weight: { label: 'Equal split', color: 'var(--holding-2)' },
  sp500: { label: benchmarkLabel, color: 'var(--text-4)', dashed: true },
})

// Calendar years a period touches, so the year table can be laid out before
// the backtest arrives. "2025-12-19".."2026-12-18" -> ['2025', '2026'].
export function yearsInPeriod(period) {
  const a = Number(String(period?.start ?? '').slice(0, 4))
  const b = Number(String(period?.end ?? '').slice(0, 4))
  if (!a || !b || b < a) return []
  return Array.from({ length: b - a + 1 }, (_, i) => String(a + i))
}

// The last cumulative return of a strategy.
export const totalReturn = s => {
  const v = s?.cumulative_returns?.values
  return v?.length ? v[v.length - 1] : null
}

const b = s => `<strong>${s}</strong>`
const PLACE = ['first', 'second', 'last']

// Where your portfolio ranks among the three on one figure, highest first,
// or null when a figure is missing. `tied` counts the others level with it.
export function rankOf(bt, field) {
  const vals = STRATEGY_KEYS.map(k => bt?.[k]?.[field])
  if (!vals.every(isNum)) return null
  const level = (a, b) => Math.abs(a - b) < 1e-9
  return {
    rank: vals.filter(v => v > vals[0] && !level(v, vals[0])).length,
    tied: vals.slice(1).filter(v => level(v, vals[0])).length,
  }
}

const placeText = ({ rank, tied }) => (tied === 2 ? 'level with the other two' : tied ? `joint ${PLACE[rank]}` : PLACE[rank])

// The insight under the metrics. HTML, built only from numbers and labels.
// tone: 'bad' when your portfolio lost money overall, 'warning' when it
// came last on Sharpe, otherwise 'neutral' (never 'good': mint is for
// interaction).
export function backtestInsight(bt, benchmarkLabel, benchmarkPhrase = benchmarkLabel) {
  const you = bt?.your_portfolio
  if (!isNum(you?.annualised_return)) return { tone: 'neutral', text: 'There is not enough history to compare the three.' }
  const eq = bt.equal_weight
  const bench = bt.sp500
  const parts = []

  parts.push(`Your portfolio returned ${b(fmtPct(you.annualised_return))} a year, against ${fmtPct(eq?.annualised_return)} for an equal split and ${fmtPct(bench?.annualised_return)} for ${benchmarkPhrase}.`)

  const r = rankOf(bt, 'annualised_return')
  const s = rankOf(bt, 'sharpe_ratio')
  if (r && s) {
    const rt = placeText(r)
    const st = placeText(s)
    if (rt === st && r.tied === 2) parts.push(`It finished ${b(rt)} on both return and risk-adjusted return (Sharpe).`)
    else if (rt === st) parts.push(`It came ${b(rt)} of the three on both return and risk-adjusted return (Sharpe).`)
    else parts.push(`On return it came ${b(rt)}; on risk-adjusted return (Sharpe), ${b(st)}.`)
  }

  if (isNum(you.max_drawdown)) {
    const others = [eq?.max_drawdown, bench?.max_drawdown].filter(isNum)
    const deeper = others.filter(d => d < you.max_drawdown).length
    const fall = `Its worst fall from a peak was ${b(fmtPct(you.max_drawdown))}`
    parts.push(others.length === 2
      ? `${fall}, ${deeper === 2 ? 'the shallowest of the three' : deeper === 0 ? 'the deepest of the three' : 'between the other two'}.`
      : `${fall}.`)
  }

  const total = totalReturn(you)
  if (isNum(total) && total <= -0.5) parts.push(`Over the whole period it lost ${b(fmtPct(-total))} of its value.`)
  parts.push('Every strategy covers the same dates, with fixed weights rebalanced daily and no trading costs.')

  const tone = isNum(total) && total < 0 ? 'bad' : s?.rank === 2 && !s.tied ? 'warning' : 'neutral'
  return { tone, text: parts.join(' ') }
}
