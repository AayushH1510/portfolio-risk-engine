import { test } from 'node:test'
import assert from 'node:assert/strict'
import { splitFigures } from './figures.js'
import { learnContent } from '../content/learnContent.js'

const pick = (text, type) => splitFigures(text).filter(p => p.type === type).map(p => p.text)

test('figures: signs, percent, decimals, thousands and roots', () => {
  assert.deepEqual(pick('Returned 18%, then +7%, from -1 to 1.5, over 1,000 runs and √252.', 'figure'), ['18%', '+7%', '-1', '1.5', '1,000', '√252'])
  assert.deepEqual(pick('a 0-100 scale, 1-in-100 days', 'figure'), ['0', '100', '1', '100'])
})

test('years, ordinals and names are words', () => {
  assert.deepEqual(pick('In 2008 and the 1990s, the 5th percentile of the S&P 500 on January 1st.', 'figure'), [])
})

test('formulas stay whole', () => {
  assert.deepEqual(pick('It is (Ending Value / Starting Value)^(1/years) − 1. Next', 'formula'), ['(Ending Value / Starting Value)^(1/years) − 1'])
  assert.deepEqual(pick('is (Portfolio Return − Risk-Free Rate) / Standard Deviation of Returns, and it', 'formula'), ['(Portfolio Return − Risk-Free Rate) / Standard Deviation of Returns'])
  assert.deepEqual(pick('the Compound Annual Growth Rate (CAGR), and Beta (or so)', 'formula'), [])
})

test('no Learn text is lost or changed', () => {
  for (const tiers of Object.values(learnContent)) {
    for (const text of Object.values(tiers)) assert.equal(splitFigures(text).map(p => p.text).join(''), text)
  }
})
