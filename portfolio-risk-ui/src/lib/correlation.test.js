import { test } from 'node:test'
import assert from 'node:assert/strict'
import { averageCorrelation, correlationLevel } from './correlation.js'
import { fmtRatio } from './format.js'

test('verdict limits: under 0.30 low, up to 0.60 moderate, above it high', () => {
  assert.deepEqual([-0.4, 0, 0.29, 0.3, 0.45, 0.6, 0.61, 1].map(correlationLevel),
    ['Low', 'Low', 'Low', 'Moderate', 'Moderate', 'Moderate', 'High', 'High'])
  // Judged on what the reader sees.
  assert.deepEqual([0.2951, 0.6049, 0.6051].map(v => [fmtRatio(v), correlationLevel(v)]),
    [['0.30', 'Moderate'], ['0.60', 'Moderate'], ['0.61', 'High']])
  assert.equal(correlationLevel(null), null)
})

test('a single holding has no correlation; a negative one keeps its true minus sign', () => {
  assert.equal(averageCorrelation({ diversification_score: { score: 100, avg_pairwise_corr: 0, label: 'Single asset' } }), null)
  assert.equal(averageCorrelation({ diversification_score: { score: 100, avg_pairwise_corr: 0, label: 'Low correlation' } }), 0)
  assert.equal(averageCorrelation({}), null)
  assert.equal(fmtRatio(averageCorrelation({ diversification_score: { avg_pairwise_corr: -0.1234 } })), '\u22120.12')
})
