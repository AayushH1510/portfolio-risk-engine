import { test } from 'node:test'
import assert from 'node:assert/strict'
import { linePath, undelta } from './lines.js'

const points = [[0, 0], [10, 20], [20, 10]]

test('linePath draws the whole line, or part of it', () => {
  assert.equal(linePath(points), 'M0 0L10 20L20 10')
  assert.equal(linePath(points, 0.25), 'M0 0L5 10')
  assert.equal(linePath(points, 0), 'M0 0')
})

test('undelta adds the steps up', () => {
  assert.deepEqual(undelta([500, -5, 10], 20), [10000, 9900, 10100])
})
