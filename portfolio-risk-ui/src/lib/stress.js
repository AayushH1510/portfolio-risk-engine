// What the app and the full report say about holdings a crisis window can't include.
export const NO_COVERAGE = 'No holding has prices for the whole window'

// `scenario` is one entry of POST /api/stress-test. Null when every holding is in.
export function excludedNote({ excluded_tickers: out, max_drawdown } = {}) {
  if (!out?.length) return null
  const note = `${out.join(', ')} left out: no prices for the whole window.`
  // With nothing left there is no figure, so nothing was scaled.
  return max_drawdown == null ? note : `${note} The other weights are scaled up to 100%.`
}
