// Builds src/content/sampleData.js, the one dataset behind every preview on the
// landing page, from two recorded API responses:
//
//   node scripts/make-sample-data.mjs analyse.json stress.json > src/content/sampleData.js
//
// analyse.json  POST /api/analyse      (the run below, benchmark SPY)
// stress.json   POST /api/stress-test  (same holdings and weights)
//
// The headline figures are copied as they are. The chart series are thinned to
// what a preview can show, so the page does not carry thousands of points.
import { readFileSync } from 'node:fs'
import { binValues } from '../src/lib/histogramCanvas.js'
import { efficientBoundary } from '../src/lib/frontier.js'

const [analyse, stress] = process.argv.slice(2, 4).map(f => JSON.parse(readFileSync(f, 'utf8')))
const round = (v, digits) => Number(v.toFixed(digits))
const every = (list, step) => list.filter((_, i) => i % step === 0 || i === list.length - 1)

const run = { tickers: analyse.correlation_matrix.tickers, weights: [0.34, 0.33, 0.33], period: '3Y', portfolioValue: 10000 }

const { portfolio_value, n_simulations, p5_final, p50_final, p95_final, prob_profit, prob_loss_10pct, percentile_bands } = analyse.monte_carlo
const data = {
  ...Object.fromEntries([
    'period', 'annualised_return', 'annualised_volatility', 'sharpe_ratio', 'sortino_ratio',
    'var_cvar', 'max_drawdown', 'beta_alpha', 'diversification_score', 'correlation_matrix', 'benchmark',
  ].map(k => [k, analyse[k]])),
  monte_carlo: { portfolio_value, n_simulations, p5_final, p50_final, p95_final, prob_profit, prob_loss_10pct },
}

const { dates, values } = analyse.cumulative_returns
const growth = every(dates.map((date, i) => ({
  date, portfolio: round(values[i], 4), benchmark: round(analyse.benchmark_cumulative.values[i], 4),
})), 5)

// The deepest point of each step, so the thinned line still reaches the headline figure.
const depth = analyse.drawdown_series.values
const drawdown = []
for (let i = 0; i < depth.length; i += 5) drawdown.push(round(Math.min(...depth.slice(i, i + 5)), 4))

const bands = every(percentile_bands.p50.map((_, day) => ({
  day, ...Object.fromEntries(Object.entries(percentile_bands).map(([k, v]) => [k, Math.round(v[day])])),
})), 7)

// The simulated paths behind the fan chart's summary lines: the first 80 of the
// 300 the API sends (themselves an unbiased sample of the 1,000), every 4th
// trading day, in steps of $10. Each path is its first value, then the change
// to each next point, which keeps the numbers short; the preview adds them up.
const STRAND_COUNT = 80, STRAND_EVERY = 4, STRAND_UNIT = 10
const strands = {
  every: STRAND_EVERY,
  unit: STRAND_UNIT,
  paths: analyse.monte_carlo.all_paths.slice(0, STRAND_COUNT).map(p => {
    const q = every(p, STRAND_EVERY).map(v => Math.round(v / STRAND_UNIT))
    return q.map((v, i) => (i ? v - q[i - 1] : v))
  }),
}

const returns = analyse.portfolio_returns
const histogram = binValues(returns, { lo: Math.min(...returns), hi: Math.max(...returns), count: 38, anchor: analyse.var_cvar.var_pct })

// The cloud on a grid of cells, one dot per cell, in ten steps of the Sharpe
// ramp: `dots[step]` is x, y, x, y, ... in cells, y downwards.
const ef = analyse.efficient_frontier
const COLS = 140, ROWS = 76, STEPS = 10
const range = (list, pad) => { const lo = Math.min(...list), hi = Math.max(...list); return [lo - (hi - lo) * pad, hi + (hi - lo) * pad] }
const [minVol, maxVol] = range(ef.vols, 0.06), [minRet, maxRet] = range(ef.returns, 0.08)
const [lo, hi] = range(ef.sharpes, 0)
const cells = new Map()
ef.vols.forEach((v, i) => {
  const x = Math.round(((v - minVol) / (maxVol - minVol)) * COLS)
  const y = Math.round((1 - (ef.returns[i] - minRet) / (maxRet - minRet)) * ROWS)
  const best = cells.get(y * 1000 + x)
  if (!best || ef.sharpes[i] > best.s) cells.set(y * 1000 + x, { x, y, s: ef.sharpes[i] })
})
const dots = Array.from({ length: STEPS }, () => [])
for (const { x, y, s } of cells.values()) dots[Math.min(STEPS - 1, Math.max(0, Math.floor(((s - lo) / (hi - lo)) * STEPS)))].push(x, y)

const frontier = {
  n: ef.vols.length,
  domain: { vol: [round(minVol, 5), round(maxVol, 5)], ret: [round(minRet, 5), round(maxRet, 5)] },
  grid: [COLS, ROWS],
  dots,
  boundary: efficientBoundary(ef.vols, ef.returns).map(p => ({ v: round(p.v, 4), r: round(p.r, 4) })),
  best: { sharpe: ef.max_sharpe_sharpe, vol: ef.max_sharpe_vol, ret: ef.max_sharpe_return },
  minVar: { vol: ef.min_vol_vol, ret: ef.min_vol_return },
}

const out = {
  run, data, growth, drawdown, bands, strands, frontier,
  histogram: { start: round(histogram.start, 5), end: round(histogram.end, 5), cutoff: analyse.var_cvar.var_pct, bins: histogram.bins.map(b => [round(b.end, 5), b.count]) },
  stress: stress.scenarios ?? stress,
}

console.log(`// GENERATED FILE: do not edit by hand. See scripts/make-sample-data.mjs.
// One recorded run of the real engine, shown in every preview on the landing page.
export const SAMPLE_CAPTION = 'Sample data: ${run.tickers.join(', ')} at 34/33/33, $10,000, three years to December 2026.'

export const SAMPLE = {
${Object.entries(out).map(([k, v]) => `  ${k}: ${JSON.stringify(v)},`).join('\n')}
}`)
