import test from 'node:test'
import assert from 'node:assert/strict'
import { periodPhrase, withSharedPeriod } from './sharedPeriod.js'
import { yearsInPeriod } from './backtest.js'
import { samePeriod } from './compare.js'

// Weekdays from `from` to `to`, as the engine's return dates.
function weekdays(from, to) {
  const out = []
  for (let t = Date.parse(from); t <= Date.parse(to); t += 864e5) if (new Date(t).getUTCDay() % 6) out.push(new Date(t).toISOString().slice(0, 10))
  return out
}
const response = dates => ({
  period: { start: '2023-12-28', end: '2026-12-24', n_days: 753, n_years: 3 },
  cumulative_returns: { dates, values: dates.map(() => 0) },
})
const three = { tickers: ['AAPL', 'ARM', 'NVDA'], startDate: '2023-12-28' }

test('a full-history portfolio is left exactly as it came', () => {
  const data = response(weekdays('2023-12-29', '2026-12-24'))
  assert.equal(withSharedPeriod(data, three), data)
  assert.equal(periodPhrase('3Y', data.period), 'over the last 3 years')
  assert.equal(periodPhrase('Max', data.period), 'since 28 Dec 2023')
  assert.equal(periodPhrase(null, data.period), 'between 28 Dec 2023 and 24 Dec 2026')
})

test('a weekend or holiday at the start is not a short history', () => {
  const data = { ...response(weekdays('2023-12-27', '2026-12-24')), period: { start: '2023-12-22', end: '2026-12-24' } }
  assert.equal(withSharedPeriod(data, { ...three, startDate: '2023-12-20' }), data)
})

test('a short-history stock gives the real dates, day count and wording', () => {
  const dates = weekdays('2025-10-22', '2026-12-24')
  const { period } = withSharedPeriod(response(dates), three)
  assert.deepEqual([period.start, period.end, period.n_days, period.n_years], ['2025-10-22', '2026-12-24', dates.length, 1.2])
  assert.equal(periodPhrase('3Y', period), 'over the last 14 months')
  assert.equal(period.short.note, 'Based on 14 months, from 22 Oct 2025, because not every holding has prices for the full period.')
  assert.deepEqual(yearsInPeriod(period), ['2025', '2026'])
  assert.equal(samePeriod({ period }, response(dates)), false)
})

test('the holding that cuts the period short is named', () => {
  const dates = weekdays('2025-10-22', '2026-12-24')
  const full = { first: '2007-02-20', last: '2026-12-24' }
  const note = (price_dates, d = dates) => withSharedPeriod({ ...response(d), price_dates }, three).period.short.note
  const arm = { first: '2025-10-21', last: '2026-12-24' }
  assert.equal(note({ AAPL: full, ARM: arm, NVDA: { ...full, first: '2025-01-06' } }), 'Based on 14 months, from 22 Oct 2025, because ARM has no earlier prices.')
  const stopped = weekdays('2023-12-29', '2025-06-30')
  assert.match(note({ AAPL: full, ARM: full, NVDA: { ...full, last: '2025-06-30' } }, stopped), /because NVDA has no later prices\.$/)
  assert.match(note({ AAPL: full, ARM: arm, NVDA: { ...full, last: '2026-06-30' } }, weekdays('2025-10-22', '2026-06-30')), /because ARM has no earlier prices and NVDA has no later ones\.$/)
  // Dates that don't explain the period: nobody is blamed.
  assert.match(note({ AAPL: full, ARM: full, NVDA: full }), /because not every holding has prices for the full period\.$/)
})

test('one holding on its own is named, even when the whole response starts late', () => {
  const data = { ...response(weekdays('2025-10-22', '2026-12-24')), period: { start: '2025-10-21', end: '2026-12-24' } }
  const { period } = withSharedPeriod(data, { tickers: ['ARM'], startDate: '2023-12-28' })
  assert.match(period.short.note, /because ARM doesn't have prices for the full period\.$/)
})

test('prices that stop early give both dates, never "over the last"', () => {
  const { period } = withSharedPeriod(response(weekdays('2023-12-29', '2025-06-30')), three)
  assert.equal(period.end, '2025-06-30')
  assert.equal(periodPhrase('3Y', period), 'between 29 Dec 2023 and 30 Jun 2025')
  assert.match(period.short.note, /^Based on 18 months, 29 Dec 2023 to 30 Jun 2025, /)
})

test('lengths read naturally', () => {
  const length = from => withSharedPeriod({ ...response(weekdays(from, '2026-12-24')), period: { start: '2016-12-28', end: '2026-12-24' } }, { ...three, startDate: '2016-12-28' }).period.short.length
  assert.equal(length('2026-12-01'), '18 trading days')
  assert.equal(length('2026-12-24'), '1 trading day')
  assert.equal(length('2024-12-24'), '24 months')
  assert.equal(length('2023-12-26'), '3 years')
  assert.equal(length('2021-06-24'), '5.5 years')
})

test('a response without dates is left alone', () => {
  const data = response([])
  assert.equal(withSharedPeriod(data, three), data)
})
