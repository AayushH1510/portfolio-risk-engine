import test from 'node:test'
import assert from 'node:assert/strict'
import { niceTicks, stackLabels } from './canvasLabels.js'

test('ticks are round and never more than asked for', () => {
  assert.deepEqual(niceTicks(-0.05, 0.05, 4), [-0.05, -0.025, 0, 0.025, 0.05])
  for (const n of [2, 3, 4, 6, 9]) assert.ok(niceTicks(-0.0731, 0.0412, n).length <= n + 1)
  assert.deepEqual(niceTicks(1, 1, 4), [])
})

test('labels that would touch go to another row, and stay inside the canvas', () => {
  const out = stackLabels([{ x: 100, width: 60 }, { x: 120, width: 60 }, { x: 300, width: 60 }, { x: 5, width: 40 }], { left: 0, right: 330 })
  assert.equal(out[0].row, 0)
  assert.equal(out[1].row, 1)
  assert.equal(out[2].start, 270)
  assert.equal(out[3].start, 0)
  for (let r = 0; r < 3; r++) {
    const row = out.filter(o => o.row === r).sort((a, b) => a.start - b.start)
    row.slice(1).forEach((o, i) => assert.ok(o.start >= row[i].start + row[i].width))
  }
})
