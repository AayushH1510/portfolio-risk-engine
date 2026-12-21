import { test } from 'node:test'
import assert from 'node:assert/strict'
import { compareInsight, compareRows, mergeGrowth, mergeMedians, monteCarloRows } from './compare.js'

const d = i => `2026-01-0${i}`
const make = (over = {}) => ({
  period: { start: d(1), end: d(4) },
  annualised_return: 0.2, annualised_volatility: 0.2, sharpe_ratio: 1, sortino_ratio: 1.2, max_drawdown: -0.1,
  var_cvar: { var_pct: -0.02, cvar_pct: -0.03 }, beta_alpha: null,
  cumulative_returns: { dates: [d(1), d(2), d(3), d(4)], values: [0.1, 0.21, 0.331, 0.4641] },
  ...over,
})
const mc = (value, end) => ({ portfolio_value: value, percentile_50: [value, end], p5_final: value * 0.8, p50_final: end, p95_final: value * 1.5, prob_profit: 0.6, prob_loss_10pct: 0.2 })

test('rows carry both values, B minus A, and the better side', () => {
  const rows = compareRows(make(), make({ annualised_return: 0.1, max_drawdown: -0.3 }))
  const r = Object.fromEntries(rows.map(x => [x.key, x]))
  assert.ok(Math.abs(r.return.diff + 0.1) < 1e-12)
  assert.equal(r.return.better, 'A')
  assert.equal(r.drawdown.better, 'A')
  assert.equal(r.volatility.better, null)
})

test('the difference matches the rounded figures beside it', () => {
  const sharpe = compareRows(make({ sharpe_ratio: -0.1349 }), make({ sharpe_ratio: -0.3351 })).find(r => r.key === 'sharpe')
  assert.equal(sharpe.diff.toFixed(2), '-0.21')
})

test('correlation: lower is better, and a single holding has none', () => {
  const corr = (avg_pairwise_corr, label) => make({ diversification_score: { score: 50, avg_pairwise_corr, label } })
  const row = (a, b) => compareRows(a, b).find(r => r.key === 'correlation')
  assert.deepEqual([row(corr(0.19), corr(0.42)).better, row(corr(0.19), corr(0.42)).diff.toFixed(2)], ['A', '0.23'])
  assert.deepEqual([row(corr(0, 'Single asset'), corr(0.42)).a, row(corr(0, 'Single asset'), corr(0.42)).better], [null, null])
})

test('no B yet: A keeps its values, nothing is a difference or a winner', () => {
  const rows = compareRows(make(), null)
  assert.equal(rows.length, 8)
  for (const r of rows) assert.deepEqual([r.b, r.diff, r.better], [null, null, null])
  assert.equal(rows[0].a, 0.2)
})

test('beta and alpha appear only when both sides have them', () => {
  const beta_alpha = { beta: 1.1, alpha: 0.02 }
  assert.equal(compareRows(make({ beta_alpha }), make()).length, 8)
  const rows = compareRows(make({ beta_alpha }), make({ beta_alpha: { beta: 0.8, alpha: 0.01 } }))
  assert.equal(rows.length, 10)
  assert.equal(rows.find(r => r.key === 'beta').better, null)
})

test('beta and alpha: shown for A alone, dropped when the benchmarks differ', () => {
  const on = benchmark => make({ benchmark, beta_alpha: { beta: 1.1, alpha: 0.02 } })
  assert.equal(compareRows(on('SPY'), null).length, 10)
  assert.equal(compareRows(on('SPY'), on('SPY')).length, 10)
  assert.equal(compareRows(on('QQQ'), on('SPY')).length, 8)
})

test('a missing Monte Carlo block on either side never throws', () => {
  const full = make({ monte_carlo: mc(1000, 1100) })
  for (const [a, b] of [[make(), full], [full, make()], [full, null], [null, null]]) {
    assert.deepEqual(mergeMedians(a, b), [])
    assert.equal(monteCarloRows(a?.monte_carlo, b?.monte_carlo)[0].diff, null)
    assert.doesNotThrow(() => compareInsight(a, b))
  }
})

test('Monte Carlo compares growth, not dollars, across starting values', () => {
  const a = make({ monte_carlo: mc(1000, 1200) })
  const b = make({ monte_carlo: mc(1_000_000, 1_100_000) })
  const median = monteCarloRows(a.monte_carlo, b.monte_carlo)[0]
  assert.equal(median.better, 'A')
  assert.deepEqual(mergeMedians(a, b).map(r => +r.b.toFixed(6)), [0, 0.1])
})

test('same period: values pass through untouched', () => {
  const { rows, rebased } = mergeGrowth(make(), make())
  assert.equal(rebased, false)
  assert.deepEqual(rows.map(r => r.a), [0.1, 0.21, 0.331, 0.4641])
})

test('different periods: joined by date and restarted from the first shared one', () => {
  const b = make({ period: { start: d(3), end: d(4) }, cumulative_returns: { dates: [d(3), d(4)], values: [0.5, 0.65] } })
  const { rows, rebased } = mergeGrowth(make(), b)
  assert.equal(rebased, true)
  assert.deepEqual(rows.map(r => r.date), [d(3), d(4)])
  assert.deepEqual(rows.map(r => [+r.a.toFixed(6), +r.b.toFixed(6)]), [[0, 0], [0.1, 0.1]])
})

test('insight: level, split decision, both losing, different periods', () => {
  assert.match(compareInsight(make(), make()).text, /The two are level/)
  assert.match(compareInsight(make(), make({ annualised_return: 0.4, sharpe_ratio: 0.5 })).text, /B earned more, but A earned more for the risk/)
  assert.equal(compareInsight(make({ annualised_return: -0.1 }), make({ annualised_return: -0.4 })).tone, 'bad')
  const other = compareInsight(make(), make({ period: { start: '2023-01-01', end: d(4) } }))
  assert.equal(other.tone, 'warning')
  assert.match(other.text, /different periods/)
})
