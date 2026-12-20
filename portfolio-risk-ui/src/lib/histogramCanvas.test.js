import test from 'node:test'
import assert from 'node:assert/strict'
import { binValues, quantile } from './histogramCanvas.js'

test('binValues puts the anchor on a bin edge and keeps every value', () => {
  const values = Array.from({ length: 500 }, (_, i) => -0.05 + (i / 499) * 0.09)
  for (const anchor of [-0.0213, 0, 0.0371, undefined]) {
    const { bins, width } = binValues(values, { lo: -0.05, hi: 0.04, count: 38, anchor })
    assert.equal(bins.reduce((a, b) => a + b.count, 0), values.length)
    if (anchor !== undefined) assert.ok(bins.some(b => Math.abs(b.start - anchor) < width * 1e-6), `anchor ${anchor} on an edge`)
    for (const b of bins) {
      if (anchor === undefined) continue
      // no bin straddles the anchor
      assert.ok(!(b.start < anchor - 1e-12 && b.end > anchor + 1e-12))
    }
  }
})

test('binValues sends values outside the range to flagged end bins', () => {
  const { bins } = binValues([-5, 1, 2, 3, 50], { lo: 0, hi: 4, count: 4 })
  assert.equal(bins[0].count, 1) // only -5: 1 starts the second bin
  assert.equal(bins.at(-1).count, 2)
  assert.equal(bins[0].openStart, true)
  assert.equal(bins.at(-1).openEnd, true)
  const plain = binValues([1, 2, 3], { lo: 0, hi: 4, count: 4 })
  assert.equal(plain.bins[0].openStart, false)
  assert.equal(plain.bins.at(-1).openEnd, false)
})

test('binValues survives a single repeated value', () => {
  const { bins } = binValues([7, 7, 7], { lo: 7, hi: 7, count: 10 })
  assert.equal(bins.reduce((a, b) => a + b.count, 0), 3)
})

test('quantile uses the backend rank rule', () => {
  const s = Array.from({ length: 1000 }, (_, i) => i)
  assert.equal(quantile(s, 0.05), 50)
  assert.equal(quantile(s, 0.5), 500)
  assert.equal(quantile(s, 1), 999)
})
