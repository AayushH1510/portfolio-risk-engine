// Run: node --test src/lib/format.test.js

import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  EMPTY, fmtPct, fmtRatio, fmtMultiple, fmtInt, fmtScore, fmtMoney, fmtMoneyFull,
  fmtMoneyCompact, fmtPrice, fmtCount, fmtDate, fmtMonth, splitUnit, toPlain,
} from './format.js'

test('missing values are an em dash in every formatter', () => {
  for (const f of [fmtPct, fmtRatio, fmtMultiple, fmtInt, fmtScore, fmtMoney, fmtMoneyFull, fmtMoneyCompact, fmtPrice, fmtCount]) {
    for (const v of [null, undefined, NaN, Infinity, '1']) assert.equal(f(v), EMPTY, `${f.name}(${v})`)
  }
})

test('negatives use U+2212, with the sign before the currency', () => {
  assert.equal(fmtPct(-0.162), '\u221216.2%')
  assert.equal(fmtRatio(-0.05), '\u22120.05')
  assert.equal(fmtMoney(-222.4), '\u2212$222')
})

test('a value that rounds to zero carries no sign', () => {
  assert.equal(fmtPct(-0.0004), '0.0%')
  assert.equal(fmtRatio(-0.001, { signed: true }), '0.00')
  assert.equal(fmtMoney(-0.3), '$0')
})

test('signed adds a plus', () => {
  assert.equal(fmtPct(0.2, { digits: 0, signed: true }), '+20%')
  assert.equal(fmtMoney(12, { signed: true }), '+$12')
})

test('dollars go compact past 7 characters, sign included', () => {
  assert.equal(fmtMoney(10000), '$10,000')
  assert.equal(fmtMoney(-9999), '\u2212$9,999')
  assert.equal(fmtMoney(-12345), '\u2212$12.3K')
  assert.equal(fmtMoney(100000), '$100K')
  assert.equal(fmtMoney(-1284330), '\u2212$1.28M')
  assert.equal(fmtMoney(10000000), '$10M')
  assert.equal(fmtMoneyFull(-1284330), '\u2212$1,284,330')
})

test('compact values that round up move to the next unit', () => {
  assert.equal(fmtMoney(999950), '$1M')
  assert.equal(fmtMoneyCompact(3.4e12), '$3.4T')
  assert.equal(fmtCount(52340000), '52.3M')
})

test('prices, scores, multiples and units', () => {
  assert.equal(fmtPrice(480.1), '$480.10')
  assert.equal(fmtScore(81.2), '81/100')
  assert.equal(fmtMultiple(8.24), '8.2x')
  assert.deepEqual(splitUnit('81/100'), ['81', '/100'])
  assert.deepEqual(splitUnit('\u221216.2%'), ['\u221216.2', '%'])
  assert.deepEqual(splitUnit(EMPTY), [EMPTY, ''])
})

test('toPlain is spreadsheet-safe', () => {
  assert.equal(toPlain(fmtPct(-0.162)), '-16.2%')
  assert.equal(toPlain(EMPTY), 'N/A')
})

test('dates', () => {
  assert.equal(fmtDate('2026-10-05T12:00:00Z'), '5 Oct 2026')
  assert.equal(fmtDate('2026-09-11'), '11 Sept 2026')
  assert.equal(fmtMonth('2026-09-01'), 'Sept 26')
  assert.equal(fmtDate('nope'), '')
  assert.equal(fmtDate(null), '')
})

test('money in other currencies carries its symbol or code', () => {
  assert.equal(fmtMoneyCompact(54198639257812, { currency: 'TWD' }), 'NT$54.2T')
  assert.equal(fmtMoneyCompact(1.238e12, { currency: 'DKK' }), 'DKK\u00a01.24T')
  assert.equal(fmtPrice(-98.25, { currency: 'EUR' }), '\u2212\u20ac98.25')
  assert.equal(fmtMoneyFull(1000, { currency: 'USD' }), '$1,000')
  // Unknown currency: no symbol, never a dollar sign.
  assert.equal(fmtMoneyCompact(2e9, { currency: null }), '2B')
  assert.equal(fmtMoneyCompact(2e9, { currency: 'pence' }), '2B')
})
