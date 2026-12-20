import test from 'node:test'
import assert from 'node:assert/strict'
import { corrStyle, corrTextContrast } from './corrColor.js'

test('every correlation cell keeps its text at 4.5:1 or better', () => {
  for (let i = -100; i <= 100; i++) {
    assert.ok(corrTextContrast(i / 100) >= 4.5, `${i / 100}: ${corrTextContrast(i / 100).toFixed(2)}`)
  }
})

test('warm for positive, cool for negative, surface at zero', () => {
  assert.match(corrStyle(1).background, / 55\)$/)
  assert.match(corrStyle(-1).background, / 245\)$/)
  assert.equal(corrStyle(0).background, 'oklch(0.225 0.012 55)')
  assert.equal(corrStyle(0).color, 'var(--text-1)')
  assert.equal(corrStyle(-1).color, 'var(--bg)')
})
