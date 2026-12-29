import { test } from 'node:test'
import assert from 'node:assert/strict'
import { heroProgress, HERO_DRAW_MS, valueAt } from './heroDraw.js'

const stops = { peak: 0.36, low: 0.59 }

test('the line starts empty, ends whole and never goes backwards', () => {
  assert.equal(heroProgress(0, stops), 0)
  assert.equal(heroProgress(HERO_DRAW_MS, stops), 1)
  let before = 0
  for (let ms = 0; ms <= HERO_DRAW_MS; ms += 10) {
    const p = heroProgress(ms, stops)
    assert.ok(p >= before, `at ${ms}`)
    before = p
  }
})

test('it reaches the low and waits there', () => {
  assert.equal(heroProgress(2300, stops), stops.low)
  assert.equal(heroProgress(2599, stops), stops.low)
})

test('a value is read off the line between two points', () => {
  const points = [[0, 100], [10, 200], [20, 50]]
  assert.equal(valueAt(points, 5), 150)
  assert.equal(valueAt(points, 0), 100)
  assert.equal(valueAt(points, 20), 50)
  assert.equal(valueAt(points, 25), 50)
})
