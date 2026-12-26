import { test } from 'node:test'
import assert from 'node:assert/strict'
import { dashboardMetrics, returnInsight } from './dashboard.js'
import { stepDigits } from './canvasLabels.js'
import { mcCards } from './monteCarlo.js'
import { frontierCards } from './frontier.js'
import { SAMPLE } from '../content/sampleData.js'

test('dashboardMetrics fills both rows and takes tones from the numbers', () => {
  const { primary, secondary } = dashboardMetrics(SAMPLE.data)
  assert.equal(primary.length, 5)
  assert.equal(secondary.length, 5)
  const byKey = Object.fromEntries([...primary, ...secondary].map(m => [m.key, m]))
  assert.equal(byKey.max_drawdown.format(byKey.max_drawdown.value), '−26.3%')
  assert.equal(byKey.max_drawdown.tone, 'bad')
  assert.equal(byKey.annual_return.tone, 'neutral')
  assert.equal(byKey.average_correlation.sub, 'Moderate')
})

test('dashboardMetrics says why beta is missing without a benchmark', () => {
  const { primary, secondary } = dashboardMetrics({ ...SAMPLE.data, benchmark: null, beta_alpha: null })
  assert.equal(primary[0].sub, 'Compound rate per year')
  assert.equal(secondary.find(m => m.key === 'beta').sub, 'Pick a benchmark to see this')
})

test('returnInsight follows the sign of each number', () => {
  assert.match(returnInsight({ ret: -0.05, vsBenchmark: -0.02, benchmarkPhrase: 'Gold' }).text, /lost <strong>5\.0% a year.*2\.0 points<\/strong> behind Gold/)
  assert.equal(returnInsight({ ret: null }).tone, 'neutral')
})

test('stepDigits keeps a 2.5% step from rounding to whole percents', () => {
  assert.deepEqual([0.05, 0.025, 0.01, 0.005, 0.0025].map(stepDigits), [0, 1, 0, 1, 2])
})

test('the landing page sample agrees with itself', () => {
  const { data, growth, drawdown, bands, strands, frontier } = SAMPLE
  assert.equal(growth[growth.length - 1].date, data.period.end)
  assert.equal(Math.min(...drawdown), Number(data.max_drawdown.toFixed(4)))
  assert.ok(Math.abs(bands[bands.length - 1].p50 - data.monte_carlo.p50_final) < 5)
  assert.equal(mcCards(data.monte_carlo)[0].value, '$12,227')
  // 80 strands, each 64 points (every 4th of 253 days) that add up from the start.
  assert.equal(strands.paths.length, 80)
  for (const p of strands.paths) {
    assert.equal(p.length, 64)
    assert.equal(p[0] * strands.unit, data.monte_carlo.portfolio_value)
  }
  const you = { vol: data.annualised_volatility, ret: data.annualised_return, sharpe: data.sharpe_ratio }
  assert.deepEqual(frontierCards({ you, best: frontier.best, minVar: frontier.minVar, n: frontier.n }).map(c => c.value), ['0.78', '0.93', '21.4%', '5,000'])
})
