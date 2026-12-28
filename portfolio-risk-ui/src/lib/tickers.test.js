import { test } from 'node:test'
import assert from 'node:assert/strict'
import { appLink, parseTickers, tickersFromSearch } from './tickers.js'

test('parseTickers trims, uppercases and removes duplicates', () => {
  assert.deepEqual(parseTickers(' aapl, msft ,AAPL,brk.b,bf-b ').tickers, ['AAPL', 'MSFT', 'BRK.B', 'BF-B'])
  assert.deepEqual(parseTickers('voo qqq').tickers, ['VOO', 'QQQ'])
  assert.deepEqual(parseTickers('AAPL,,').tickers, ['AAPL'])
})

test('parseTickers takes 1 to 5, counted after duplicates', () => {
  assert.equal(parseTickers('A,B,C,D,E,a').tickers.length, 5)
  assert.match(parseTickers('A,B,C,D,E,F').error, /You have 6/)
  for (const empty of ['', '  ', ',', null, undefined]) assert.match(parseTickers(empty).error, /at least one/)
})

test('parseTickers refuses other characters and never repeats them', () => {
  for (const bad of ['<script>alert(1)</script>', 'AAPL,M$FT', 'AAPL/MSFT', '-', '.', 'ÄAPL', 'ABCDEFGHIJK']) {
    const { tickers, error } = parseTickers(bad)
    assert.equal(tickers, null)
    assert.equal(error, 'Use ticker symbols like AAPL or BRK.B, with commas between them.')
  }
})

test('tickersFromSearch reads /app?tickers= and leaves plain /app alone', () => {
  assert.equal(tickersFromSearch(''), null)
  assert.equal(tickersFromSearch('?fixture=stress'), null)
  assert.equal(tickersFromSearch('?tickers='), null)
  assert.deepEqual(tickersFromSearch('?tickers=aapl%2C%20msft').tickers, ['AAPL', 'MSFT'])
  assert.ok(tickersFromSearch('?tickers=%3Cimg%20src=x%3E').error)
})

test('a link the landing page builds reads back as the same list', () => {
  const link = appLink('/app', ['AAPL', 'BRK.B'])
  assert.equal(link, '/app?tickers=AAPL,BRK.B')
  assert.deepEqual(tickersFromSearch(link.slice(4)).tickers, ['AAPL', 'BRK.B'])
})
