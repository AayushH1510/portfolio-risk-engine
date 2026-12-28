// Builds the data behind the landing page and its dashboard preview, from one
// recorded run of the real engine and one set of daily prices:
//
//   node scripts/make-sample-data.mjs analyse.json stress.json prices.csv
//
// analyse.json  POST /api/analyse      AAPL, MSFT, GOOGL at 34/33/33, $10,000, 3 years, benchmark SPY
// stress.json   POST /api/stress-test  same holdings and weights
// prices.csv    date,AAPL,MSFT,GOOGL   daily adjusted closes from 2005-10-03 (data_fetcher.fetch_closing_prices)
//
// Writes, thinned and rounded to what the page can show:
//   src/content/sampleData.js      the dashboard preview and the growth charts
//   src/content/home/crashes.json  the 2008 line and the three crash losses (first screen)
//   src/content/home/fan.json      simulated years, bear / base / bull
//   src/content/home/ask.json      frontier dots and daily-return bars
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { binValues } from '../src/lib/histogramCanvas.js'

const [analysePath, stressPath, pricesPath] = process.argv.slice(2)
const analyse = JSON.parse(readFileSync(analysePath, 'utf8'))
const stressResponse = JSON.parse(readFileSync(stressPath, 'utf8'))
const stress = stressResponse.scenarios ?? stressResponse
const round = (v, digits) => Number(v.toFixed(digits))
const write = (file, text) => {
  writeFileSync(fileURLToPath(new URL(`../src/content/${file}`, import.meta.url)), text)
  console.log(`${file}: ${text.length} bytes`)
}
// Every `step`th index, plus the last and any in `keep`.
const thin = (n, step, keep = []) => Array.from({ length: n }, (_, i) => i).filter(i => i % step === 0 || i === n - 1 || keep.includes(i))
const range = (list, pad) => { const lo = Math.min(...list), hi = Math.max(...list); return [lo - (hi - lo) * pad, hi + (hi - lo) * pad] }

const WEIGHTS = [0.34, 0.33, 0.33]
const START = 10000
const run = { tickers: analyse.correlation_matrix.tickers, weights: WEIGHTS, period: '3Y', portfolioValue: START }

// ── The dashboard preview and the growth charts ─────────────────────────────
const { portfolio_value, n_simulations, p5_final, p50_final, p95_final, prob_profit, prob_loss_10pct } = analyse.monte_carlo
const data = {
  ...Object.fromEntries([
    'period', 'annualised_return', 'annualised_volatility', 'sharpe_ratio', 'sortino_ratio',
    'var_cvar', 'max_drawdown', 'beta_alpha', 'diversification_score', 'correlation_matrix', 'benchmark',
  ].map(k => [k, analyse[k]])),
  monte_carlo: { portfolio_value, n_simulations, p5_final, p50_final, p95_final, prob_profit, prob_loss_10pct },
}

const { dates, values } = analyse.cumulative_returns
const depth = analyse.drawdown_series.values
const trough = depth.indexOf(Math.min(...depth))
const peak = values.indexOf(Math.max(...values.slice(0, trough + 1)))
const kept = thin(dates.length, 5, [peak, trough])
const growth = kept.map(i => ({ date: dates[i], portfolio: round(values[i], 4), benchmark: round(analyse.benchmark_cumulative.values[i], 4) }))
// Where the largest fall starts and ends in `growth`.
const fall = [kept.indexOf(peak), kept.indexOf(trough)]
const benchmarkDrawdown = (() => {
  let top = 1, worst = 0
  for (const v of analyse.benchmark_cumulative.values) { top = Math.max(top, 1 + v); worst = Math.min(worst, (1 + v) / top - 1) }
  return round(worst, 4)
})()

// The deepest point of each step, so the thinned line still reaches the headline figure.
const drawdown = []
for (let i = 0; i < depth.length; i += 5) drawdown.push(round(Math.min(...depth.slice(i, i + 5)), 4))

const out = { run, data, growth, fall, benchmarkDrawdown, drawdown }
write('sampleData.js', `// GENERATED FILE: do not edit by hand. See scripts/make-sample-data.mjs.
// One recorded run of the real engine, behind every figure on the landing page.
export const SAMPLE_CAPTION = 'Sample data: ${run.tickers.join(', ')} at 34/33/33, $10,000, three years to December 2026.'

export const SAMPLE = {
${Object.entries(out).map(([k, v]) => `  ${k}: ${JSON.stringify(v)},`).join('\n')}
}
`)

// ── 2008 ────────────────────────────────────────────────────────────────────
// The stress test's own arithmetic (compute_stress_scenario): the weights are held
// fixed every day, so the portfolio is rebalanced daily. Scaled to $10,000 at the
// peak. Its low has to land on the stress test's figure, or this stops.
// Day 0 is the first of the stress test's window. The days before it are negative:
// wide screens show them, to put the peak at the headline's left edge.
const BEFORE = 300
const crash = stress[0]
const prices = readFileSync(pricesPath, 'utf8').trim().split(/\r?\n/).slice(1).map(l => l.split(','))
  .map(([date, ...p]) => ({ date: date.slice(0, 10), p: p.map(Number) }))
  .filter(r => r.date <= '2010-06-30')
const first = prices.findIndex(r => r.date === '2007-10-01')
const rows = prices.slice(first - BEFORE)
let wealth = 1
const line = rows.map((r, i) => {
  if (i) wealth *= 1 + WEIGHTS.reduce((s, w, k) => s + w * (r.p[k] / rows[i - 1].p[k] - 1), 0)
  return { date: r.date, v: wealth }
})
const earlier = line.splice(0, BEFORE)
const at = date => line.findIndex(r => r.date === date)
const crashPeak = at(crash.peak_date), low = at(crash.trough_date)
const back = low + crash.recovery_days
const dollars = i => Math.round((line[i].v / line[crashPeak].v) * START)
if (Math.abs(dollars(low) / START - 1 - crash.max_drawdown) > 0.0002 || dollars(back) < START || dollars(back - 1) >= START) {
  throw new Error('The 2008 line does not match the stress test')
}
if (earlier.some(r => r.v >= line[crashPeak].v)) throw new Error('The line has an earlier, higher peak')
const days = thin(line.length, 3, [crashPeak, low, back])
const before = thin(BEFORE, 3).slice(0, -1).map(i => [i - BEFORE, Math.round((earlier[i].v / line[crashPeak].v) * START)])
write('home/crashes.json', JSON.stringify({
  line: { last: line.length - 1, peak: crashPeak, low, back, backDate: line[back].date, points: [...before, ...days.map(i => [i, dollars(i)])] },
  losses: stress.map(s => s.max_drawdown),
}))

// ── Simulated years ─────────────────────────────────────────────────────────
// 80 paths per scenario out of the 300 the API sends, picked evenly across the
// final values of all 1,000: for each of 80 equal slices, the unused path that ends
// closest to its middle. In order of final value, so the first `losing` paths are
// the ones that end below the start. Every 5th day in steps of $20, each path as its
// first value and then the change to each next point.
const COUNT = 80, EVERY = 5, UNIT = 20
const fan = { every: EVERY, unit: UNIT, last: 252, start: START }
for (const name of ['bear', 'base', 'bull']) {
  const mc = analyse[`monte_carlo_${name}`]
  const finals = [...mc.final_values].sort((a, b) => a - b)
  const pool = mc.all_paths.map(p => ({ p, end: p[p.length - 1] }))
  const picked = Array.from({ length: COUNT }, (_, k) => {
    const target = finals[Math.floor(((k + 0.5) / COUNT) * finals.length)]
    const best = pool.reduce((b, c, i) => (Math.abs(c.end - target) < Math.abs(pool[b].end - target) ? i : b), 0)
    return pool.splice(best, 1)[0]
  }).sort((a, b) => a.end - b.end)
  const deltas = p => thin(p.length, EVERY).map(i => Math.round(p[i] / UNIT)).map((v, i, q) => (i ? v - q[i - 1] : v))
  fan[name] = {
    win: mc.prob_profit,
    ends: [mc.p95_final, mc.p50_final, mc.p5_final].map(Math.round),
    losing: picked.filter(s => s.end < START).length,
    median: deltas(mc.percentile_bands.p50),
    paths: picked.map(s => deltas(s.p)),
  }
}
write('home/fan.json', JSON.stringify(fan))

// ── Frontier and daily returns ──────────────────────────────────────────────
// One dot per cell of a fine grid, in five steps of return per unit of risk:
// dots[step] is x, y, x, y, ... in cells, y downwards.
const ef = analyse.efficient_frontier
const COLS = 1000, ROWS = 750, STEPS = 5
const [minVol, maxVol] = range(ef.vols, 0.05), [minRet, maxRet] = range(ef.returns, 0.06)
const [lo, hi] = range(ef.sharpes, 0)
const cells = new Map()
ef.vols.forEach((v, i) => {
  const x = Math.round(((v - minVol) / (maxVol - minVol)) * COLS)
  const y = Math.round((1 - (ef.returns[i] - minRet) / (maxRet - minRet)) * ROWS)
  const cell = y * (COLS + 1) + x
  if (!(cells.get(cell)?.s >= ef.sharpes[i])) cells.set(cell, { x, y, s: ef.sharpes[i] })
})
const dots = Array.from({ length: STEPS }, () => [])
for (const { x, y, s } of cells.values()) dots[Math.min(STEPS - 1, Math.floor(((s - lo) / (hi - lo)) * STEPS))].push(x, y)
const place = (vol, ret) => ({ x: round((vol - minVol) / (maxVol - minVol), 4), y: round((ret - minRet) / (maxRet - minRet), 4), ret: round(ret, 6) })

const returns = analyse.portfolio_returns
const histogram = binValues(returns, { lo: Math.min(...returns), hi: Math.max(...returns), count: 38, anchor: analyse.var_cvar.var_pct })
// The axis ends with the main group: at the first long run of empty bars after the
// tallest. Days beyond it are counted in the last bar.
const GAP = 5
const counts = histogram.bins.map(b => b.count)
const end = counts.findIndex((_, i) => i > counts.indexOf(Math.max(...counts)) && counts.slice(i, i + GAP).every(n => n === 0) && i + GAP <= counts.length)
const beyond = end < 0 ? 0 : counts.splice(end).reduce((a, b) => a + b, 0)
counts[counts.length - 1] += beyond
write('home/ask.json', JSON.stringify({
  frontier: {
    n: ef.vols.length, grid: [COLS, ROWS], dots,
    best: place(ef.max_sharpe_vol, ef.max_sharpe_return), bestWeights: ef.max_sharpe_weights,
    yours: place(data.annualised_volatility, data.annualised_return),
  },
  // Bars up to `losing` lie entirely beyond VaR 95%. `beyond`: days added to the last bar.
  histogram: { losing: histogram.bins.filter(b => b.end <= analyse.var_cvar.var_pct + 1e-9).length, counts, beyond },
}))
