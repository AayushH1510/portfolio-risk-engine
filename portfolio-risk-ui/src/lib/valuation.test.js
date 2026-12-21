import { test } from 'node:test'
import assert from 'node:assert/strict'
import { rankHoldings, valuationInsight } from './valuation.js'

const s = (ticker, vg_score, over = {}) => ({ ticker, vg_score, error: null, is_fund: false, flags: [], ...over })
const order = list => rankHoldings(list).map(x => `${x.ticker}:${x.rank ?? '—'}`)

test('lowest score first, whatever order the response came in', () => {
  assert.deepEqual(order([s('A', 0.4), s('B', 0.1), s('C', 0.2)]), ['B:1', 'C:2', 'A:3'])
})

test('no score, a fund and a failed holding get no rank and sort last', () => {
  assert.deepEqual(
    order([s('NONE', null), s('FUND', 0.01, { is_fund: true }), s('A', 0.4), { ticker: 'BAD', error: 'Ticker not found.' }, s('B', 0.1)]),
    ['B:1', 'A:2', 'NONE:—', 'FUND:—', 'BAD:—'],
  )
  assert.deepEqual(order([s('X', null), s('Y', undefined)]), ['X:—', 'Y:—'])
})

test('equal scores share a rank', () => {
  assert.deepEqual(order([s('A', 0.2), s('B', 0.2), s('C', 0.3)]), ['A:1', 'B:1', 'C:3'])
})

test('insight names the ends, the unranked, the failed and the serious flags', () => {
  const list = rankHoldings([s('A', 0.4, { flags: [{ severity: 'high' }] }), s('B', 0.1), s('C', null), { ticker: 'D', error: 'x' }])
  const { tone, text } = valuationInsight(list)
  assert.equal(tone, 'warning')
  assert.match(text, /<strong>B<\/strong> costs the least/)
  assert.match(text, /C has no score/)
  assert.match(text, /D did not load/)
  assert.match(text, /A carries at least one serious/)
  assert.match(valuationInsight(rankHoldings([s('A', 0.4)])).text, /Only <strong>A/)
  assert.match(valuationInsight(rankHoldings([s('A', null)])).text, /no ranking/)
})

test('insight explains dropped growth and other currencies', () => {
  const text = list => valuationInsight(rankHoldings(list)).text
  const jpm = s('JPM', null, { rev_growth_dropped: 'bank', currency: 'USD', market_cap: 8e11 })
  const tsm = s('TSM', 0.4, { currency: 'TWD', market_cap: 5.4e13 })
  const all = text([jpm, tsm, s('BIO', null, { rev_growth_dropped: 'implausible' })])
  assert.match(all, /JPM is a bank, so it has no score: reported revenue is not reliable for banks/)
  assert.match(all, /BIO has no score: its reported revenue growth is too large/)
  assert.match(all, /TSM has its market cap in another currency/)
  assert.doesNotMatch(all, /needs sales data/)
  assert.doesNotMatch(text([tsm]), /another currency/)
  assert.deepEqual(order([s('AAPL', 0.5, { currency: 'USD', market_cap: 3e12 }), jpm, tsm]), ['TSM:1', 'AAPL:2', 'JPM:—'])
})
