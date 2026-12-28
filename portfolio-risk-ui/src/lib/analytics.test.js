import { test } from 'node:test'
import assert from 'node:assert/strict'
import { withoutQuery } from './analytics.js'

test('a visit is recorded without the stocks in its address', () => {
  const url = 'https://varense.vercel.app/app'
  assert.deepEqual(withoutQuery({ type: 'pageview', url: `${url}?tickers=AAPL,MSFT#x` }), { type: 'pageview', url })
  assert.equal(withoutQuery({ type: 'pageview', url }).url, url)
})
