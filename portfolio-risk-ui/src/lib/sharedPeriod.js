// The engine only uses days on which every holding has a price, but the `period`
// it sends covers the whole request. This finds the days really used, so every
// date, day count and "over the last ..." matches the figures beside it.
import { fmtDate } from './format.js'

const daysBetween = (a, b) => (Date.parse(b) - Date.parse(a)) / 864e5

// The first return comes one trading day after the first price: at most five days
// over a holiday weekend. The first price can trail the requested date a bit more.
const FIRST_RETURN_GAP = 5
const REQUEST_GAP = 10

function lengthText(start, end, tradingDays) {
  const days = daysBetween(start, end)
  const months = Math.round(days / 30.4375)
  if (months < 2) return `${tradingDays} trading ${tradingDays === 1 ? 'day' : 'days'}`
  if (months < 36) return `${months} months`
  return `${Math.round(days / 36.525) / 10} years`
}

// Returns the response with `period` corrected, plus `period.short` ({ length,
// endsEarly, note }) when the holdings share less than was asked for. When they
// cover it all, the response comes back untouched.
export function withSharedPeriod(data, { tickers, startDate }) {
  const dates = data?.cumulative_returns?.dates
  if (!dates?.length || !data.period) return data
  const start = dates[0]
  const end = dates[dates.length - 1]
  const startsLate = daysBetween(data.period.start, start) > FIRST_RETURN_GAP || daysBetween(startDate, start) > REQUEST_GAP
  const endsEarly = daysBetween(end, data.period.end) > FIRST_RETURN_GAP
  if (!startsLate && !endsEarly) return data

  const length = lengthText(start, end, dates.length)
  // The response doesn't say which of several holdings is the short one.
  const who = tickers.length === 1 ? `${tickers[0]} doesn't have` : 'not every holding has'
  const span = endsEarly ? `${fmtDate(start)} to ${fmtDate(end)}` : `from ${fmtDate(start)}`
  return {
    ...data,
    period: {
      start, end, n_days: dates.length, n_years: Math.round(dates.length / 25.2) / 10,
      short: { length, endsEarly, note: `Based on ${length}, ${span}, because ${who} prices for the full period.` },
    },
  }
}

const PHRASES = {
  '1M': 'over the last month', '3M': 'over the last 3 months', '6M': 'over the last 6 months',
  '1Y': 'over the last year', '3Y': 'over the last 3 years', '5Y': 'over the last 5 years',
}

// `chosen` is the period button, or null for custom dates.
export function periodPhrase(chosen, period) {
  const { short } = period
  if (!chosen || short?.endsEarly) return `between ${fmtDate(period.start)} and ${fmtDate(period.end)}`
  if (short) return `over the last ${short.length}`
  return PHRASES[chosen] ?? `since ${fmtDate(period.start)}`
}
