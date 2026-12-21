import test from 'node:test'
import assert from 'node:assert/strict'
import { excludedNote } from './stress.js'

test('excludedNote: names the holdings left out and says the rest were scaled', () => {
  assert.equal(excludedNote({ excluded_tickers: ['V', 'TSLA'], max_drawdown: -0.5 }),
    'V, TSLA left out: no prices for the whole window. The other weights are scaled up to 100%.')
})

test('excludedNote: says nothing about scaling when there is no figure', () => {
  assert.equal(excludedNote({ excluded_tickers: ['V'], max_drawdown: null }), 'V left out: no prices for the whole window.')
})

test('excludedNote: null when every holding is in', () => {
  assert.equal(excludedNote({ excluded_tickers: [], max_drawdown: -0.5 }), null)
  assert.equal(excludedNote(), null)
})
