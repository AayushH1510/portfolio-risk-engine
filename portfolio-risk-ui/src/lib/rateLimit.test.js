// Which backend responses become the busy notice, and which kind.
import test from 'node:test'
import assert from 'node:assert/strict'
import { busyFromError, busyInfo, secondsUntil } from './rateLimit.js'

test('the minute limit counts down and tries again by itself, once', () => {
  const body = { detail: 'Varense has used up its free market data for this minute.', limit: 'minute', retry_after: 36 }
  const busy = busyInfo(503, body)
  assert.deepEqual([busy.kind, busy.auto, secondsUntil(busy.retryAt)], ['minute', true, 36])
  assert.equal(busyInfo(503, body, true).auto, false)
})

test('the daily limit has a time but no countdown or retry of its own', () => {
  const busy = busyInfo(503, { detail: 'x', limit: 'day', retry_after: 7200 })
  assert.deepEqual([busy.kind, busy.auto, secondsUntil(busy.retryAt)], ['day', undefined, 7200])
})

test('a provider that did not answer is not called a limit', () => {
  assert.deepEqual(busyInfo(503, { detail: "The market data provider didn't answer.", limit: 'provider', retry_after: null }), { kind: 'provider' })
})

test('Finnhub and the per-visitor limiter', () => {
  assert.deepEqual(busyInfo(503, { detail: 'Finnhub rate limit reached (60 calls/minute). Please try again in a minute.' }), { kind: 'data' })
  assert.deepEqual(busyInfo(429, { detail: 'Too many requests (20 per 1 minute). Please wait a moment and try again.' }), { kind: 'visitor' })
})

test('every other error keeps its own message', () => {
  assert.equal(busyInfo(503, { detail: 'Something went wrong processing your request. Please try again.' }), null)
  assert.equal(busyInfo(404, { detail: 'Ticker not found: ZZZZ' }), null)
  assert.equal(busyInfo(500, { detail: 'rate limit' }), null)
  assert.equal(busyInfo(503, { detail: [{ msg: 'rate limit' }] }), null)
  assert.equal(busyInfo(503, undefined), null)
  assert.equal(busyFromError({}), null)
  assert.equal(busyFromError({ response: { status: 429 } }).kind, 'visitor')
})

test('the countdown stops at zero', () => {
  assert.deepEqual([secondsUntil(10_001, 9000), secondsUntil(9000, 9000), secondsUntil(0, 9000)], [2, 0, 0])
})
