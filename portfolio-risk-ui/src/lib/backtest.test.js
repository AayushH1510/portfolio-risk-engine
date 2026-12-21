import test from 'node:test'
import assert from 'node:assert/strict'
import { backtestInsight, rankOf, totalReturn, yearsInPeriod } from './backtest.js'

const plain = html => html.replace(/<[^>]+>/g, '')
const strat = (ret, sharpe, dd, total) => ({
  annualised_return: ret, sharpe_ratio: sharpe, max_drawdown: dd,
  cumulative_returns: { dates: ['a', 'b'], values: [0, total] },
})

test('yearsInPeriod lists every calendar year the period touches', () => {
  assert.deepEqual(yearsInPeriod({ start: '2025-12-19', end: '2026-12-18' }), ['2025', '2026'])
  assert.deepEqual(yearsInPeriod({ start: '2026-11-20', end: '2026-12-18' }), ['2026'])
  assert.deepEqual(yearsInPeriod({ start: '2020-01-02', end: '2024-12-31' }).length, 5)
  assert.deepEqual(yearsInPeriod(null), [])
  assert.deepEqual(yearsInPeriod({ start: '2026-01-01', end: '2025-01-01' }), [])
})

test('rankOf counts how many strategies beat yours', () => {
  const bt = { your_portfolio: strat(0.1, 1, -0.1, 0.1), equal_weight: strat(0.2, 0.5, -0.2, 0.2), sp500: strat(0.05, 2, -0.3, 0.05) }
  assert.deepEqual(rankOf(bt, 'annualised_return'), { rank: 1, tied: 0 })
  assert.deepEqual(rankOf(bt, 'sharpe_ratio'), { rank: 1, tied: 0 })
  const level = { your_portfolio: strat(0.1), equal_weight: strat(0.1), sp500: strat(0.3) }
  assert.deepEqual(rankOf(level, 'annualised_return'), { rank: 1, tied: 1 })
  assert.equal(rankOf({ your_portfolio: strat(null) }, 'sharpe_ratio'), null)
})

test('backtestInsight: first on everything, shallowest fall', () => {
  const bt = { your_portfolio: strat(0.2, 1.5, -0.1, 0.2), equal_weight: strat(0.1, 0.8, -0.2, 0.1), sp500: strat(0.05, 0.4, -0.3, 0.05) }
  const out = backtestInsight(bt, 'S&P 500', 'the S&P 500')
  assert.match(plain(out.text), /returned 20\.0% a year, against 10\.0% for an equal split and 5\.0% for the S&P 500\./)
  assert.match(plain(out.text), /came first of the three on both return and risk-adjusted return/)
  assert.match(plain(out.text), /−10\.0%, the shallowest of the three/)
  assert.equal(out.tone, 'neutral')
})

test('backtestInsight: a portfolio that loses most of its value', () => {
  const bt = { your_portfolio: strat(-0.9998, -12.48, -0.871, -0.871), equal_weight: strat(-0.9998, -11, -0.904, -0.904), sp500: strat(-0.312, -1.2, -0.312, -0.312) }
  const out = backtestInsight(bt, 'S&P 500')
  const text = plain(out.text)
  assert.match(text, /On return it came joint second; on risk-adjusted return \(Sharpe\), last\./)
  assert.match(text, /between the other two/)
  assert.match(text, /lost 87\.1% of its value/)
  assert.equal(out.tone, 'bad')
})

test('backtestInsight: last on Sharpe but up overall is a warning, and missing data is handled', () => {
  const bt = { your_portfolio: strat(0.05, 0.1, -0.3, 0.05), equal_weight: strat(0.1, 0.8, -0.2, 0.1), sp500: strat(0.08, 0.6, -0.1, 0.08) }
  const out = backtestInsight(bt, 'S&P 500')
  assert.match(plain(out.text), /came last of the three on both/)
  assert.match(plain(out.text), /the deepest of the three/)
  assert.equal(out.tone, 'warning')
  assert.match(plain(out.text), /fixed weights rebalanced daily and no trading costs/)
  assert.match(backtestInsight(null, 'S&P 500').text, /not enough history/)
  for (const t of [0.5, -0.5]) assert.notEqual(backtestInsight({ ...bt, your_portfolio: strat(t, t, -0.1, t) }, 'X').tone, 'good')
})

test('backtestInsight: three-way ties read as level, not first', () => {
  const same = strat(-0.9998, -12.48, -0.871, -0.871)
  const out = plain(backtestInsight({ your_portfolio: same, equal_weight: strat(-0.9998, -12.48, -0.904, -0.904), sp500: strat(-0.9998, -12.48, -0.312, -0.312) }, 'Benchmark').text)
  assert.match(out, /finished level with the other two on both return and risk-adjusted return/)
  assert.doesNotMatch(out, /came first/)
})

test('totalReturn is the last cumulative value', () => {
  assert.equal(totalReturn(strat(0, 0, 0, -0.87)), -0.87)
  assert.equal(totalReturn({}), null)
})
