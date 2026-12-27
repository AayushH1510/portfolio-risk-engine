// Ticker lists typed on the landing page or carried in /app?tickers=. Both sides
// use this, so a list the landing page accepts is one the app accepts.
export const MAX_TICKERS = 5
const TICKER = /^[A-Z0-9][A-Z0-9.-]{0,9}$/

// { tickers, error }: one of the two is null. The messages never repeat what was
// typed, so nothing from a link reaches the page.
export function parseTickers(text) {
  const tickers = [...new Set(String(text ?? '').toUpperCase().split(/[\s,;]+/).filter(Boolean))]
  if (!tickers.length) return { tickers: null, error: 'Type at least one ticker, like AAPL.' }
  if (tickers.some(t => !TICKER.test(t))) return { tickers: null, error: 'Use ticker symbols like AAPL or BRK.B, with commas between them.' }
  if (tickers.length > MAX_TICKERS) return { tickers: null, error: `Up to five tickers at a time. You have ${tickers.length}.` }
  return { tickers, error: null }
}

// null when the address has no tickers, so /app opens as usual.
export function tickersFromSearch(search) {
  const value = new URLSearchParams(search).get('tickers')
  return value?.trim() ? parseTickers(value) : null
}

export const appLink = (appUrl, tickers) => `${appUrl}?tickers=${tickers.join(',')}`
