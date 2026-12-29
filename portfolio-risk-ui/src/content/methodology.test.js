import { test } from 'node:test'
import assert from 'node:assert/strict'
import { groups, settings } from './methodology.ts'
import { SAMPLE } from './sampleData.js'

const items = groups.flatMap(g => g.items)
const by = id => items.find(m => m.id === id)

test('every id is unique, and every measure says something', () => {
  const ids = [...groups, ...items].map(x => x.id)
  assert.equal(new Set(ids).size, ids.length)
  for (const m of items) assert.ok(m.name && m.plain, m.id)
})

test('old links to a measure still work', () => {
  for (const id of ['annualised-return', 'annualised-volatility', 'sharpe-ratio', 'sortino-ratio', 'treynor-ratio', 'information-ratio', 'value-at-risk', 'cvar-expected-shortfall', 'max-drawdown', 'beta-alpha', 'average-correlation', 'rolling-metrics', 'monte-carlo', 'efficient-frontier', 'stress-testing', 'backtesting']) assert.ok(by(id), id)
})

test('the worked sums give the figure the app shows', () => {
  for (const [id, value] of [['sharpe-ratio', SAMPLE.data.sharpe_ratio], ['sortino-ratio', SAMPLE.data.sortino_ratio]]) {
    const [top, rate, bottom, answer] = by(id).example.match(/[\d.]+(?=%?`)/g).map(Number)
    assert.equal(answer, Number(value.toFixed(2)))
    assert.ok(Math.abs((top - rate) / bottom - answer) < 0.01, id)
  }
})

test('nothing is left blank or written with a long dash', () => {
  const text = JSON.stringify([groups, settings])
  assert.ok(!/NaN|undefined|\u2014/.test(text))
})
