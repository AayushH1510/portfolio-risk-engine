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

test('point labels never overlap each other or any marker, and stay in bounds', async () => {
  const { placePointLabels } = await import('./canvasLabels.js')
  const bounds = { left: 0, top: 0, right: 300, bottom: 200 }
  const cases = [
    // three markers on the same spot
    [[150, 100], [150, 100], [150, 100]],
    // tight cluster in a corner
    [[2, 2], [8, 6], [14, 3]],
    // a diagonal run
    [[100, 100], [112, 92], [124, 84]],
  ]
  const area = (a, b) => Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) * Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y))
  for (const pts of cases) {
    const items = pts.map(([x, y]) => ({ x, y, width: 60, height: 13, r: 5 }))
    const out = placePointLabels(items, bounds)
    const rects = out.map(o => ({ x: o.lx, y: o.ly, w: o.width, h: o.height }))
    for (const r of rects) {
      assert.ok(r.x >= 0 && r.y >= 0 && r.x + r.w <= 300 && r.y + r.h <= 200, 'in bounds')
      for (const m of out) assert.equal(area(r, { x: m.x - 5, y: m.y - 5, w: 10, h: 10 }), 0, 'clear of markers')
    }
    for (let i = 0; i < rects.length; i++) for (let j = i + 1; j < rects.length; j++) assert.equal(area(rects[i], rects[j]), 0, 'labels apart')
  }
})
