import test from 'node:test'
import assert from 'node:assert/strict'
import { evenPercents, equalWeights, isEvenSplit, linkPercents, wholeDollars, wholePercents } from './weights.js'

const sum = list => list.reduce((a, b) => a + b, 0)

test('an equal dollar split adds up exactly, remainder on the last holding', () => {
  assert.deepEqual(wholeDollars(equalWeights(3), 10000), [3333, 3333, 3334])
  for (const value of [1, 2, 7, 100, 9999, 10000, 1234567, 10000000]) {
    for (const n of [1, 2, 3, 4, 5]) {
      const split = wholeDollars(equalWeights(n), value)
      assert.equal(sum(split), value)
      assert.ok(split.every(v => v >= 0))
    }
  }
})

test('dollar amounts survive the trip through weights', () => {
  const amounts = [2900, 4100, 3000]
  assert.deepEqual(wholeDollars(amounts.map(a => a / 10000), 10000), amounts)
})

test('percents add up to 100', () => {
  assert.deepEqual(wholePercents(equalWeights(3)), [33, 33, 34])
  assert.deepEqual(wholePercents([0.22, 0.21, 0.2, 0.19, 0.18]), [22, 21, 20, 19, 18])
})

test('only a rounded even split counts as even', () => {
  assert.ok(isEvenSplit([0.34, 0.33, 0.33]))
  assert.ok(isEvenSplit([0.33, 0.33, 0.34]))
  assert.ok(!isEvenSplit([0.5, 0.3, 0.2]))
})

test('evenPercents splits into whole percents that add up', () => {
  assert.deepEqual(evenPercents(3), [0.33, 0.33, 0.34])
  assert.deepEqual(evenPercents(1), [1])
  for (const n of [1, 2, 3, 4, 5]) assert.ok(Math.abs(evenPercents(n).reduce((a, b) => a + b) - 1) < 1e-9)
})

test('a link gives the leftover percent to the first holding, editing tickers to the last', () => {
  assert.deepEqual(linkPercents(3), [0.34, 0.33, 0.33])
  assert.deepEqual(linkPercents(1), [1])
  assert.deepEqual(linkPercents(5), [0.2, 0.2, 0.2, 0.2, 0.2])
  assert.deepEqual(evenPercents(3), [0.33, 0.33, 0.34])
})
