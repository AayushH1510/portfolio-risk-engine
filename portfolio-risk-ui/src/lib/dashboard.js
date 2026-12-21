// The Dashboard's metric cards and return sentence, worked out from an analysis
// response. Pure functions, shared with the landing page's preview.
import { getBenchmarkLabel } from './benchmarks.js'
import { averageCorrelation, correlationLevel } from './correlation.js'
import { fmtMoney, fmtMoneyFull, fmtPct, fmtRatio, isNum } from './format.js'

const loss = v => (v < 0 ? 'bad' : 'neutral')
const watch = on => (on ? 'warning' : 'neutral')

// { key, label, value, format, tone, sub, title?, tour? } per card. `key` is also
// the metric's name in content/metricExplanations.
export function dashboardMetrics(data) {
  const {
    annualised_return: ret, annualised_volatility: vol, sharpe_ratio: sharpe, sortino_ratio: sortino,
    max_drawdown: dd, var_cvar: vc, beta_alpha: ba,
  } = data
  const correlation = averageCorrelation(data)
  const level = correlationLevel(correlation)

  const hasBenchmark = !!data.benchmark
  const benchmarkLabel = hasBenchmark ? getBenchmarkLabel(data.benchmark) : 'None'
  const noBeta = hasBenchmark ? 'Not enough shared history' : 'Pick a benchmark to see this'

  const primary = [
    { key: 'annual_return', label: 'Annual return', value: ret, format: fmtPct, tone: loss(ret),
      sub: ba ? `${benchmarkLabel} returned ${fmtPct(ba.benchmark_return)}` : 'Compound rate per year' },
    { key: 'volatility', label: 'Volatility', value: vol, format: fmtPct, tone: watch(vol >= 0.35), sub: 'Size of typical swings, per year' },
    { key: 'sharpe_ratio', label: 'Sharpe ratio', value: sharpe, format: fmtRatio, tone: watch(sharpe < 1), sub: 'Above 1.0 is good', tour: 'sharpe-card' },
    { key: 'sortino_ratio', label: 'Sortino ratio', value: sortino, format: fmtRatio, tone: watch(sortino < 1), sub: 'Counts downside swings only' },
    { key: 'max_drawdown', label: 'Max drawdown', value: dd, format: fmtPct, tone: loss(dd), sub: 'Largest fall from a peak' },
  ]
  const secondary = [
    { key: 'var_95', label: 'VaR 95%', value: vc?.var_dollar, format: fmtMoney, title: fmtMoneyFull(vc?.var_dollar), tone: loss(vc?.var_dollar),
      sub: 'One day in 20 is worse than this' },
    { key: 'cvar_95', label: 'CVaR 95%', value: vc?.cvar_dollar, format: fmtMoney, title: fmtMoneyFull(vc?.cvar_dollar), tone: loss(vc?.cvar_dollar),
      sub: 'Average loss on those days' },
    { key: 'average_correlation', label: 'Correlation', value: correlation, format: fmtRatio, tone: watch(level === 'High'),
      sub: level ?? 'Needs at least two holdings' },
    { key: 'beta', label: 'Beta', value: ba?.beta, format: fmtRatio, tone: watch(ba?.beta > 1.5), sub: ba ? `${benchmarkLabel} = 1.00` : noBeta },
    { key: 'alpha', label: 'Alpha', value: ba?.alpha, format: fmtPct, tone: loss(ba?.alpha), sub: ba ? 'Return per year beyond its market risk' : noBeta },
  ]

  return { primary, secondary }
}

// The return summary under the growth chart. Every clause follows the sign of
// its own number, so it can't say "grew at −5%" or "beat by −1%".
export function returnInsight({ ret, vsBenchmark, benchmarkPhrase, mc, heavyError }) {
  if (!isNum(ret)) return { tone: 'neutral', text: "There isn't enough data in this window to work out a return." }

  const flat = Math.abs(ret) < 0.0005
  let text = flat
    ? 'Your portfolio ended this window where it started'
    : `Your portfolio ${ret > 0 ? 'grew at' : 'lost'} <strong>${fmtPct(Math.abs(ret))} a year</strong>`
  if (isNum(vsBenchmark)) {
    const points = fmtRatio(Math.abs(vsBenchmark) * 100, { digits: 1 })
    text += points === '0.0'
      ? `, level with ${benchmarkPhrase}`
      : `, <strong>${points} points</strong> ${vsBenchmark > 0 ? 'ahead of' : 'behind'} ${benchmarkPhrase}`
  }
  text += '. '
  text += isNum(mc?.p50_final)
    ? `Median 1-year projection: <strong>${fmtMoney(mc.p50_final)}</strong> (${fmtPct(mc.prob_profit, { digits: 0 })} chance of profit).`
    : heavyError
      ? "The 1-year projection couldn't be loaded."
      : 'The 1-year projection appears here once the simulation finishes.'

  return { tone: ret < 0 && !flat ? 'bad' : vsBenchmark < 0 ? 'warning' : 'neutral', text }
}
