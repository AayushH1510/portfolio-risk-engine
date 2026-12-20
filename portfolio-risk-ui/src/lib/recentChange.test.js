import test from 'node:test'
import assert from 'node:assert/strict'
import { recentChange } from './recentChange.js'

test('keeps the last 30 points and restates them from the first', () => {
  const values = Array.from({ length: 40 }, (_, i) => i / 10)
  const out = recentChange({ dates: values.map((_, i) => `d${i}`), values })
  assert.equal(out.length, 30)
  assert.deepEqual(out[0], { date: 'd10', change: 0 })
  assert.ok(Math.abs(out[29].change - (4.9 / 2 - 1)) < 1e-12)
})

test('null when there is nothing to draw', () => {
  for (const s of [undefined, null, { dates: [], values: [] }, { dates: ['a'], values: [0.1] }]) {
    assert.equal(recentChange(s), null)
  }
})
